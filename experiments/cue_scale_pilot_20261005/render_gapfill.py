"""Gap filling, step 2: render the coalitions of the 7-player game {cue 0, cue 1, cue 2, block 0..3}.

A coalition is written as 7 characters, 1 = kept, 0 = removed, in the order cue 0, cue 1, cue 2,
block 0, block 1, block 2, block 3.  The removed players' regions (cue masks r0..r2, blocks of
gapfill_blocks.py) are united and inpainted exactly as everywhere else in this experiment
(SD1.5, location-free prompt, pasted back inside the removed area only), K = SEEDS inpaintings.

Of the 128 coalitions, the 16 with all blocks kept or all blocks removed exist already (the
original, the r* states and the x* states), so 112 are rendered here.
Writes RUNS/render_gap/<key>/g<coalition>__inp_s<seed>.png.

  python render_gapfill.py [--limit N]
"""
import argparse
import json
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

C.activate("georanker")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from diffusers import StableDiffusionInpaintPipeline  # noqa: E402
from PIL import Image  # noqa: E402

from render import work_size  # noqa: E402

SEEDS = [0, 1, 2, 3]
N_BLOCKS = 4


def new_coalitions():
    return ["".join(z) for z in product("10", repeat=3 + N_BLOCKS) if len(set(z[3:])) == 2]


def removed_region(masks, blocks, z):
    region = np.zeros(blocks.shape, bool)
    for k in range(3):
        if z[k] == "0":
            region |= masks[f"r{k}"]
    for j in range(N_BLOCKS):
        if z[3 + j] == "0":
            region |= blocks == j
    return region


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    plan = json.loads((C.RUNS / "plan.json").read_text(encoding="utf-8"))[:a.limit]
    pipe = StableDiffusionInpaintPipeline.from_pretrained(str(C.SD_INPAINT), torch_dtype=torch.float16, variant="fp16",
                                                          safety_checker=None, local_files_only=True).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    todo = new_coalitions()
    for p in plan:
        out = C.RUNS / "render_gap" / p["key"]
        out.mkdir(parents=True, exist_ok=True)
        W, H = p["size"]
        img = Image.open(C.RUNS / "render" / p["key"] / "original.png").convert("RGB")
        src = np.array(img)
        masks = dict(np.load(C.RUNS / "masks" / f"{p['key']}.npz"))
        blocks = np.load(C.RUNS / "gapfill" / f"{p['key']}.npz")["blocks"]
        gw, gh = work_size(W, H)
        small = img.resize((gw, gh), Image.LANCZOS)
        for z in todo:
            paths = [out / f"g{z}__inp_s{s}.png" for s in SEEDS]
            if all(q.exists() for q in paths):
                continue
            region = removed_region(masks, blocks, z)
            msmall = Image.fromarray((region * 255).astype(np.uint8)).resize((gw, gh), Image.NEAREST)
            gens = pipe(prompt=C.PROMPT, negative_prompt=C.NEGATIVE, image=small, mask_image=msmall,
                        num_inference_steps=30, guidance_scale=7.5, strength=1.0, height=gh, width=gw,
                        num_images_per_prompt=len(SEEDS),
                        generator=[torch.Generator("cuda").manual_seed(4000 + s) for s in SEEDS]).images
            for gen, path in zip(gens, paths):
                full = src.copy()
                full[region] = np.array(gen.resize((W, H), Image.LANCZOS))[region]
                assert (full[~region] == src[~region]).all()
                Image.fromarray(full).save(path)
        print("rendered", p["key"], flush=True)


if __name__ == "__main__":
    main()
