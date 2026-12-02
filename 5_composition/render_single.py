"""Cue composition, stage 1 (decided with the user on 2026-10-21): single-cue releases of the two-cue photos.

Question: does the leakage of mechanism A add over cues?  In the full release every sensitive region is redrawn for
its own decoy.  A single-cue release redraws ONE region for its decoy and the other region(s) with uniform weights,
i.e. exactly as in the reference R.  Everything else is the loc200 run of attacker_first_20261011/protect_a_render.py:
same base.png (uniform redraw of all regions, seed 21), same order of the regions, same seeds (22 + k), same decoy
of the same draw (plan() of protect_a_render.py, seeded by the photo key), same corpus (loc200), prompt, IP-Adapter
scale and steps.  So single_e<i>_r<r>_c<k>.png differs from the full release rel_e<i>_r<r>.png only in the
conditioning of the regions other than k, and from ref.png only in the conditioning of region k.

Stage 1 = the photos of the cue table with exactly two sensitive regions (65 photos; the interaction of two cues is
then determined by the two single-cue releases alone), all 9 eps of the loc200 run, all 4 draws: 2 x 36 releases per
photo.  Check: ref.png is rendered again by this code and compared with the stored one (should be identical).

Writes RUNS/<key>/single_e<i>_r<r>_c<k>.png and meta.json (decoys copied from the loc200 meta).  Resumable.

Stage 2 (2026-10-24, user's decision after stage 1): the photos with 3, 4 or 5 sensitive regions (85 photos), one
single-cue release per region (n per eps and draw, each n inpaints): --stage 2.

  <uv python 3.12> render_single.py [--stage 2] [key ...]
"""
import os
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
import protect_a_render as PR  # noqa: E402  (activates georanker; defines EPS, SEED, plan, conditioning, ...)

import numpy as np  # noqa: E402

from cue_table import TABLE, load_table  # noqa: E402
from segment import RUNS as RUNS_A, original  # noqa: E402

RUNS = Path(os.environ.get("GEOBAYES_RUNS", "D:/GeoBayes_runs")) / "cue_composition_20261021"
SRC = RUNS_A / "protect_a_loc200"
STAGES = {1: (2,), 2: (3, 4, 5)}          # stage -> numbers of sensitive regions (stage 2 added 2026-10-24)


def photos(counts=STAGES[1]):
    """Cue-table photos whose number of sensitive regions is in counts, with a finished loc200 run, table order."""
    return [p for p in load_table() if sum(c["selected"] for c in p["cues"]) in counts
            and (SRC / p["key"] / "meta.json").exists()]


def main(only, counts=STAGES[1]):
    import torch
    from diffusers import StableDiffusionInpaintPipeline
    from PIL import Image
    from render import protected_region  # common/render.py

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
    for p in photos(counts):
        key = p["key"]
        if only and key not in only:
            continue
        out = RUNS / key
        out.mkdir(parents=True, exist_ok=True)
        src_meta = json.loads((SRC / key / "meta.json").read_text(encoding="utf-8"))
        assert src_meta["corpus_size"] == len(h) and src_meta["eps"] == [PR.EPS[i] for i in run], key
        d = np.load(TABLE / "masks" / f"{key}.npz")
        regions = [protected_region(d["labels"] == j) for j in np.flatnonzero(d["selected"])]
        n_cues = len(regions)
        assert n_cues in counts and n_cues == len(src_meta["cues"]), key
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
        release([vglob] * n_cues, out / "ref_check.png")
        stored = np.array(Image.open(SRC / key / "ref.png").convert("RGB")).astype(int)
        again = np.array(Image.open(out / "ref_check.png").convert("RGB")).astype(int)
        check = float(np.abs(stored - again).mean())
        decoys = PR.plan(p)
        meta = dict(eps=src_meta["eps"], draws=PR.DRAWS, cues=src_meta["cues"], ref_check_mean_abs_diff=check, releases={})
        for i in run:
            eps = PR.EPS[i]
            for r in range(PR.DRAWS):
                full = src_meta["releases"][f"rel_e{i}_r{r}.png"]
                assert np.allclose(full["decoy"], [pl for pl, _ in decoys[i][r]]), (key, i, r)     # same decoys as the run
                for k in range(n_cues):                  # cue k at its decoy, every other cue as in R
                    conds = [vglob] * n_cues
                    conds[k] = PR.conditioning(h, corpus, decoys[i][r][k][0], eps, norm)
                    name = f"single_e{i}_r{r}_c{k}.png"
                    release(conds, out / name)
                    meta["releases"][name] = dict(eps=eps, draw=r, cue=k, full=f"rel_e{i}_r{r}.png",
                                                  decoy=full["decoy"][k], decoy_km=full["decoy_km"][k])
        (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        print(f"rendered {key} {len(meta['releases'])} single-cue releases; ref check mean abs diff {check:.3f}", flush=True)
    print("== render done", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    stage = int(a.pop(a.index("--stage") + 1)) if "--stage" in a else 1
    main([x for x in a if x != "--stage"], STAGES[stage])
