"""Gap filling, second level: render the contexts of gapfill_refine.py.  For a refined block j with
sub-blocks a and b and a context S (kept first-level players), two coalitions are rendered: S + a
(sub-block b and every player outside S removed) and S + b.  Inpainting as everywhere else in this
experiment, K = SEEDS.

A coalition is written as in render_gapfill.py (7 characters, 1 = kept, 0 = removed), with the
refined block's character replaced by the sub-block that is kept, a or b.
Writes RUNS/render_gap2/<key>/g<coalition>__inp_s<seed>.png.
"""
import json
import sys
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


def name(z, j, h):
    return "".join("ab"[h] if i == j else ("1" if k else "0") for i, k in enumerate(z))


def removed_region(masks, blocks, sub, z, j, h):
    """Everything outside the kept players of context z, plus the sub-block of j that is not kept."""
    region = np.zeros(blocks.shape, bool)
    for i in range(7):
        if i == j:
            region |= sub == 2 * (j - 3) + (1 - h)
        elif not z[i]:
            region |= masks[f"r{i}"] if i < 3 else blocks == i - 3
    return region


def main():
    plan = json.loads((C.RUNS / "plan.json").read_text(encoding="utf-8"))
    pipe = StableDiffusionInpaintPipeline.from_pretrained(str(C.SD_INPAINT), torch_dtype=torch.float16, variant="fp16",
                                                          safety_checker=None, local_files_only=True).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for p in plan:
        ref = np.load(C.RUNS / "gapfill2" / f"{p['key']}.npz")
        out = C.RUNS / "render_gap2" / p["key"]
        out.mkdir(parents=True, exist_ok=True)
        W, H = p["size"]
        img = Image.open(C.RUNS / "render" / p["key"] / "original.png").convert("RGB")
        src = np.array(img)
        masks = dict(np.load(C.RUNS / "masks" / f"{p['key']}.npz"))
        blocks = np.load(C.RUNS / "gapfill" / f"{p['key']}.npz")["blocks"]
        gw, gh = work_size(W, H)
        small = img.resize((gw, gh), Image.LANCZOS)
        for j, Z in zip(ref["blocks"], ref["contexts"]):
            for z in Z:
                for h in (0, 1):
                    paths = [out / f"g{name(z, j, h)}__inp_s{s}.png" for s in SEEDS]
                    if all(q.exists() for q in paths):
                        continue
                    region = removed_region(masks, blocks, ref["sub"], z, j, h)
                    msmall = Image.fromarray((region * 255).astype(np.uint8)).resize((gw, gh), Image.NEAREST)
                    gens = pipe(prompt=C.PROMPT, negative_prompt=C.NEGATIVE, image=small, mask_image=msmall,
                                num_inference_steps=30, guidance_scale=7.5, strength=1.0, height=gh, width=gw,
                                num_images_per_prompt=len(SEEDS),
                                generator=[torch.Generator("cuda").manual_seed(5000 + s) for s in SEEDS]).images
                    for gen, path in zip(gens, paths):
                        full = src.copy()
                        full[region] = np.array(gen.resize((W, H), Image.LANCZOS))[region]
                        assert (full[~region] == src[~region]).all()
                        Image.fromarray(full).save(path)
        print("rendered", p["key"], len(ref["blocks"]), "blocks", flush=True)


if __name__ == "__main__":
    main()
