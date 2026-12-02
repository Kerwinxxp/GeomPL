"""Step 3 (mechanism A, 2026-10-13, decided by the user): decoy redraw whose content gets more generic as eps shrinks.

What is wrong with protect_render.py for a frozen attacker (check_floor.py, check_fixed_by_decoy.py): the redraw is
always conditioned on the 16 public photos nearest to the decoy, so a far decoy still shows sharp content of some
place; eps changes where the picture points, not how much it says.  Mechanism A keeps the noise on the location, in
km, and changes what is drawn.  One eps, one distance (haversine km), fixed before any result:

  per cue  each sensitive region of the cue table gets its own decoy place, drawn independently:
           L' ~ density proportional to exp(-eps d(L, L') / 2) on the sphere (all of the Earth, no candidate set)
  content  the region is redrawn conditioned on ALL public photos j (the 4368 of the earlier experiment), weighted
           by exp(-eps d(L', g_j) / 2): the mean ViT-H embedding of the places the decoy could stand for.  Small eps
           = wide = generic content; large eps = narrow = content of the neighbourhood of L'.
  eps -> 0 the weights become uniform whatever L' is, so the release tends to the reference below.
  reference R = the same procedure with uniform weights for every region (same seeds): the release at eps -> 0.

Procedure (deterministic given the conditionings; SD1.5 inpainting + IP-Adapter 0.6, 30 steps, as protect_render.py):
  base   all sensitive regions redrawn at once with uniform weights, seed 21
  then   region k = 1..n redrawn in turn on the current canvas with its own conditioning, seed 22 + k
The redrawn pixels depend on the true place only through the decoys, as before.
Common random numbers: draw r of cue k keeps the same bearing and the same quantile of the distance at every eps,
so its decoy moves along one great circle towards the true place as eps grows.

Photos: the deck's running example and the first 9 of the cue table (table order), chosen before any result.
Writes RUNS/protect_a/<key>/base.png, ref.png, rel_e<i>_r<draw>.png, meta.json.

Corpus variant loc200 (user's decision, 2026-10-13, after the first pilot): only the public photos that show where
they were taken - GeoCLIP places them within 200 km of their GPS (corpus_select.py; 1482 of 4368).  Everything else
is the same: same decoys, same seeds, the reference is the uniform mean of the photos kept.  eps up to 10 only
(also decided on 2026-10-13: the mean mPL of the first pilot does not move between eps 10 and 50).
Writes RUNS/protect_a_loc200/<key>/...
--all: every photo of the cue table instead of the 10 pilot photos (user's decision, 2026-10-13, for loc200, after
the pilot).  Photos already rendered are skipped, so an interrupted run is resumed by the same command.

  <uv python 3.12> protect_a_render.py [--corpus loc200] [--all] [key ...]
"""
import os
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
import common as C  # noqa: E402

C.activate("georanker")

import numpy as np  # noqa: E402

from cue_table import TABLE, load_table  # noqa: E402
from segment import RUNS, original  # noqa: E402

EMB = Path(os.environ.get("GEOBAYES_RUNS", "D:/GeoBayes_runs")) / "gps_control_pilot_20261004/emb.npz"
EPS = [0.05, 0.25, 0.5, 1, 2, 3.5, 5, 7.5, 10, 15, 20, 50]             # nats / 1000 km
DRAWS, SEED, IPA_SCALE, R_EARTH = 4, 21, 0.6, 6371.0088
PROMPT = "realistic photo, matching the surrounding scene and lighting"
NEG = "blurry, distorted, text, watermark, low quality, gray patch, collage"
EXAMPLE = "158307292"
CORPUS = {"all": dict(folder="protect_a", limit_km=None, eps_max=None),            # variant -> output folder, corpus rule
          "loc200": dict(folder="protect_a_loc200", limit_km=200.0, eps_max=10)}


def keys():
    table = [p["key"] for p in load_table()]
    return [EXAMPLE] + [k for k in table if k != EXAMPLE][:9]


def decoy_distance_km(eps, u):
    """Quantile u of the distance of the decoy: density on the sphere proportional to exp(-eps d / 2)."""
    th = np.linspace(0, np.pi, 400001)
    cdf = np.cumsum(np.sin(th) * np.exp(-eps / 1000 * R_EARTH * th / 2))
    return float(np.interp(u, cdf / cdf[-1], th) * R_EARTH)


def destination(lat, lon, bearing, km):
    p, l, b, a = np.radians(lat), np.radians(lon), bearing, km / R_EARTH
    p2 = np.arcsin(np.sin(p) * np.cos(a) + np.cos(p) * np.sin(a) * np.cos(b))
    l2 = l + np.arctan2(np.sin(b) * np.sin(a) * np.cos(p), np.cos(a) - np.sin(p) * np.sin(p2))
    return [float(np.degrees(p2)), float((np.degrees(l2) + 180) % 360 - 180)]


def conditioning(h, corpus, place, eps, norm):
    lw = -eps / 1000 * C.haversine_km(np.asarray(place)[None], corpus) / 2
    w = np.exp(lw - lw.max())
    v = (w[:, None] * h).sum(0) / w.sum()
    return v / np.linalg.norm(v) * norm


def plan(p):
    """Decoys of every release of a photo: [eps index][draw][cue] -> (place, distance km)."""
    rng = np.random.default_rng(int(p["key"]))
    n = sum(c["selected"] for c in p["cues"])
    u, bearing = rng.random((DRAWS, n)), rng.random((DRAWS, n)) * 2 * np.pi
    out = []
    for eps in EPS:
        out.append([[(destination(*p["gps"], bearing[r, k], decoy_distance_km(eps, u[r, k])), decoy_distance_km(eps, u[r, k]))
                     for k in range(n)] for r in range(DRAWS)])
    return out


def main(only, variant="all", everything=False):
    import torch
    from diffusers import StableDiffusionInpaintPipeline
    from PIL import Image
    from render import protected_region  # common/render.py

    cfg = CORPUS[variant]
    table = {p["key"]: p for p in load_table()}
    z = np.load(EMB)
    h, corpus = z["h"].astype(np.float64), z["gps"]
    if cfg["limit_km"] is not None:
        sel = np.load(RUNS / "corpus_geoclip_error.npz")
        assert (sel["ids"] == z["ids"]).all()
        keep = sel["err_km"] <= cfg["limit_km"]
        h, corpus = h[keep], corpus[keep]
    run = [i for i, e in enumerate(EPS) if cfg["eps_max"] is None or e <= cfg["eps_max"]]       # indices into EPS
    print("corpus", variant, len(h), "photos; eps", [EPS[i] for i in run], flush=True)
    norm = float(np.median(np.linalg.norm(h, axis=1)))
    vglob = h.mean(0) / np.linalg.norm(h.mean(0)) * norm
    ipa = next((C.HUB / "models--h94--IP-Adapter/snapshots").iterdir())
    pipe = StableDiffusionInpaintPipeline.from_pretrained(str(C.SD_INPAINT), torch_dtype=torch.float16, variant="fp16",
                                                          safety_checker=None, local_files_only=True).to("cuda")
    pipe.load_ip_adapter(str(ipa), subfolder="models", weight_name="ip-adapter_sd15.safetensors", local_files_only=True)
    pipe.set_ip_adapter_scale(IPA_SCALE)
    pipe.set_progress_bar_config(disable=True)
    for key in only or (keys() + [k for k in table if k not in keys()] if everything else keys()):
        p = table[key]
        out = RUNS / cfg["folder"] / key
        out.mkdir(parents=True, exist_ok=True)
        img = np.array(Image.open(original(key)).convert("RGB"))
        d = np.load(TABLE / "masks" / f"{key}.npz")
        regions = [protected_region(d["labels"] == j) for j in np.flatnonzero(d["selected"])]
        union = np.logical_or.reduce(regions)
        H, W = union.shape
        s = 512 / max(W, H)
        gw, gh = int(round(W * s / 8)) * 8, int(round(H * s / 8)) * 8

        def inpaint(canvas, region, v, seed):
            B = canvas.copy()
            B[region] = 127
            v = torch.tensor(v, dtype=torch.float16, device="cuda")
            gen = pipe(prompt=PROMPT, negative_prompt=NEG, image=Image.fromarray(B).resize((gw, gh), Image.LANCZOS),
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
                canvas = inpaint(canvas, regions[k], v, SEED + 1 + k)
            Image.fromarray(canvas).save(path)

        if not (out / "base.png").exists():
            Image.fromarray(inpaint(img, union, vglob, SEED)).save(out / "base.png")
        base = np.array(Image.open(out / "base.png").convert("RGB"))
        release([vglob] * len(regions), out / "ref.png")
        decoys = plan(p)
        meta = dict(eps=[EPS[i] for i in run], draws=DRAWS, corpus=variant, corpus_size=len(h),
                    cues=[c["name"] for c in p["cues"] if c["selected"]], releases={})
        for i in run:                                             # file names keep the index of eps in EPS
            eps = EPS[i]
            for r in range(DRAWS):
                name = f"rel_e{i}_r{r}.png"
                release([conditioning(h, corpus, place, eps, norm) for place, _ in decoys[i][r]], out / name)
                meta["releases"][name] = dict(eps=eps, draw=r, decoy=[pl for pl, _ in decoys[i][r]],
                                              decoy_km=[km for _, km in decoys[i][r]])
        (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        print("rendered", key, len(regions), "regions,", len(meta["releases"]), "releases", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    variant = args.pop(args.index("--corpus") + 1) if "--corpus" in args else "all"
    main([a for a in args if a not in ("--corpus", "--all")], variant, "--all" in args)
