"""More draws for the per-photo view (user, 2026-10-27): 10 decoy draws instead of 4 for six example photos.

The main run has 4 draws per eps (draws 0-3, decoys from plan() of protect_a_render.py).  Six extra draws 4-9 are
added here for both the full release (every cue at its decoy) and the single-cue releases (one cue at its decoy, the
others as in R), so that each curve of plot_per_photo.py is the mean of 10 draws and its band the range of 10.
Fixed before any number was computed:
  decoys     draws 4-9 use their own random stream, rng = default_rng([key, 1]) (the stream of plan() cannot be
             extended without changing draws 0-3): the same law, L' ~ exp(-eps d / 2) on the sphere, common random
             numbers across eps as in plan().  Draws 0-3 stay exactly the stored ones.
  rendering  identical to render_single.py / protect_a_render.py (same base, order, seeds 22 + k, corpus loc200).
  scoring    as score.py, the same candidate set; prior R of the loc200 run.
Writes RUNS/<key>/extra/rel_e<i>_r<r>.png, single_e<i>_r<r>_c<k>.png, meta.json and RUNS/scores_extra/<key>.npz.

  <uv python 3.12> render_extra.py render|score [key ...]       default keys: the six photos of fig_per_photo
"""
import os
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP_A = HERE.parent / "attacker_first_20261011"
STAGE = sys.argv[1] if len(sys.argv) > 1 else "render"
sys.path.insert(0, str(EXP_A))
if STAGE == "render":
    import protect_a_render as PR  # noqa: E402  (georanker)
else:
    sys.path.insert(0, str(EXP_A.parent / "cue_scale_pilot_20261005"))
    import common as C  # noqa: E402
    C.activate("streetclip")
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from cue_table import TABLE, load_table  # noqa: E402
from segment import RUNS as RUNS_A, original  # noqa: E402

RUNS = Path(os.environ.get("GEOBAYES_RUNS", "D:/GeoBayes_runs")) / "cue_composition_20261021"
SRC = RUNS_A / "protect_a_loc200"
KEYS = ["1300383440", "43779838", "482474082", "253013198", "181848051", "1077208489"]
EXTRA = list(range(4, 10))


def extra_plan(p, n, eps_list):
    rng = np.random.default_rng([int(p["key"]), 1])
    u, bearing = rng.random((len(EXTRA), n)), rng.random((len(EXTRA), n)) * 2 * np.pi
    return {e: [[(PR.destination(*p["gps"], bearing[j, k], PR.decoy_distance_km(e, u[j, k])), PR.decoy_distance_km(e, u[j, k]))
                 for k in range(n)] for j in range(len(EXTRA))] for e in eps_list}


def render(keys):
    import torch
    from diffusers import StableDiffusionInpaintPipeline
    from PIL import Image
    from render import protected_region  # experiments/mpl_eps_expmech

    cfg = PR.CORPUS["loc200"]
    z = np.load(PR.EMB)
    h, corpus = z["h"].astype(np.float64), z["gps"]
    sel = np.load(RUNS_A / "corpus_geoclip_error.npz")
    assert (sel["ids"] == z["ids"]).all()
    keep = sel["err_km"] <= cfg["limit_km"]
    h, corpus = h[keep], corpus[keep]
    run = [i for i, e in enumerate(PR.EPS) if e <= cfg["eps_max"]]
    norm = float(np.median(np.linalg.norm(h, axis=1)))
    vglob = h.mean(0) / np.linalg.norm(h.mean(0)) * norm
    ipa = next((PR.C.HUB / "models--h94--IP-Adapter/snapshots").iterdir())
    pipe = StableDiffusionInpaintPipeline.from_pretrained(str(PR.C.SD_INPAINT), torch_dtype=torch.float16, variant="fp16",
                                                          safety_checker=None, local_files_only=True).to("cuda")
    pipe.load_ip_adapter(str(ipa), subfolder="models", weight_name="ip-adapter_sd15.safetensors", local_files_only=True)
    pipe.set_ip_adapter_scale(PR.IPA_SCALE)
    pipe.set_progress_bar_config(disable=True)
    table = {p["key"]: p for p in load_table()}
    for key in keys:
        p = table[key]
        out = RUNS / key / "extra"
        out.mkdir(parents=True, exist_ok=True)
        d = np.load(TABLE / "masks" / f"{key}.npz")
        regions = [protected_region(d["labels"] == j) for j in np.flatnonzero(d["selected"])]
        n = len(regions)
        H, W = regions[0].shape
        s = 512 / max(W, H)
        gw, gh = int(round(W * s / 8)) * 8, int(round(H * s / 8)) * 8

        def inpaint(canvas, region, v, seed):              # identical to protect_a_render.py
            B = canvas.copy()
            B[region] = 127
            v = torch.tensor(v, dtype=torch.float16, device="cuda")
            gen = pipe(prompt=PR.PROMPT, negative_prompt=PR.NEG, image=Image.fromarray(B).resize((gw, gh), Image.LANCZOS),
                       mask_image=Image.fromarray((region * 255).astype(np.uint8)).resize((gw, gh), Image.NEAREST),
                       ip_adapter_image_embeds=[torch.stack([torch.zeros_like(v), v])[:, None, :]],
                       num_inference_steps=30, guidance_scale=7.5, strength=1.0, height=gh, width=gw,
                       generator=torch.Generator("cuda").manual_seed(seed)).images[0]
            B[region] = np.array(gen.resize((W, H), Image.LANCZOS))[region]
            return B

        def release(conds, path):
            if path.exists():
                return
            canvas = base
            for k, v in enumerate(conds):
                canvas = inpaint(canvas, regions[k], v, PR.SEED + 1 + k)
            Image.fromarray(canvas).save(path)

        base = np.array(Image.open(SRC / key / "base.png").convert("RGB"))
        eps_list = [PR.EPS[i] for i in run]
        decoys = extra_plan(p, n, eps_list)
        meta = dict(eps=eps_list, draws=EXTRA, cues=[c["name"] for c in p["cues"] if c["selected"]], releases={})
        for i in run:
            e = PR.EPS[i]
            for j, r in enumerate(EXTRA):
                conds = [PR.conditioning(h, corpus, place, e, norm) for place, _ in decoys[e][j]]
                name = f"rel_e{i}_r{r}.png"
                release(conds, out / name)
                meta["releases"][name] = dict(eps=e, draw=r, cue=None, decoy=[pl for pl, _ in decoys[e][j]],
                                              decoy_km=[km for _, km in decoys[e][j]])
                for k in range(n):
                    single = [vglob] * n
                    single[k] = conds[k]
                    name = f"single_e{i}_r{r}_c{k}.png"
                    release(single, out / name)
                    meta["releases"][name] = dict(eps=e, draw=r, cue=k, full=f"rel_e{i}_r{r}.png",
                                                  decoy=decoys[e][j][k][0], decoy_km=decoys[e][j][k][1])
        (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        print(f"rendered extra {key}: {n} cues, {len(meta['releases'])} releases", flush=True)
    print("== render done", flush=True)


def score(keys):
    import torch
    from PIL import Image
    sys.path.insert(0, str(C.ROOT / "experiments/attacker_geoclip"))
    from adapter import GeoClipScorer
    table = {p["key"]: p for p in load_table()}
    geo = GeoClipScorer([{"gps": [0.0, 0.0]}])
    (RUNS / "scores_extra").mkdir(exist_ok=True)
    for key in keys:
        dst = RUNS / "scores_extra" / f"{key}.npz"
        if dst.exists():
            continue
        meta = json.loads((RUNS / key / "extra" / "meta.json").read_text(encoding="utf-8"))
        gps, kind = C.candidates(*table[key]["gps"])
        stored = np.load(RUNS_A / "protect_a_loc200_scores" / f"{key}.npz")
        assert np.allclose(stored["gps"], gps), key
        with torch.no_grad():
            g = torch.tensor(np.asarray(gps, np.float32), device="cuda")
            geo.gps_features = torch.nn.functional.normalize(geo.location(g), dim=1)
        files = list(meta["releases"])
        rows = [geo.score([Image.open(RUNS / key / "extra" / f).convert("RGB")])[0] for f in files]
        np.savez(dst, files=np.array(files), scores=np.array(rows, float), gps=gps, kind=np.array(kind))
        print(f"scored extra {key} {len(files)} images", flush=True)
    print("== score done", flush=True)


if __name__ == "__main__":
    ks = [a for a in sys.argv[2:]] or KEYS
    {"render": render, "score": score}[STAGE](ks)
