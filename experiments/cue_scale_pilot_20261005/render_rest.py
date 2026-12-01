"""Removal states in which the rest of the photo (everything outside the three cue regions) is also
removed, for the 4-player Shapley value {cue 0, cue 1, cue 2, rest}.

  x       rest removed, all three cues kept
  x0 ..   rest and cue 0 removed (likewise x1, x2, x01, x02, x12)
  x012    everything removed (the image is generated from the location-free prompt alone)

Same inpainting as render_removals.py (SD1.5, location-free prompt, K = SEEDS_OTHER), pasted back
inside the removed area only.  Writes RUNS/render/<key>/x*__inp_s<seed>.png.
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

STATES = ["x", "x0", "x1", "x2", "x01", "x02", "x12", "x012"]


def rest_mask(masks, state):
    union = np.logical_or.reduce([masks[f"r{k}"] for k in range(3)])
    removed = ~union
    for k in state[1:]:
        removed |= masks[f"r{k}"]
    return removed


def main():
    plan = json.loads((C.RUNS / "plan.json").read_text(encoding="utf-8"))
    pipe = StableDiffusionInpaintPipeline.from_pretrained(str(C.SD_INPAINT), torch_dtype=torch.float16, variant="fp16",
                                                          safety_checker=None, local_files_only=True).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for p in plan:
        out = C.RUNS / "render" / p["key"]
        W, H = p["size"]
        img = Image.open(out / "original.png").convert("RGB")
        src = np.array(img)
        masks = dict(np.load(C.RUNS / "masks" / f"{p['key']}.npz"))
        gw, gh = work_size(W, H)
        small = img.resize((gw, gh), Image.LANCZOS)
        for state in STATES:
            region = rest_mask(masks, state)
            msmall = Image.fromarray((region * 255).astype(np.uint8)).resize((gw, gh), Image.NEAREST)
            for seed in C.SEEDS_OTHER:
                path = out / f"{state}__inp_s{seed}.png"
                if path.exists():
                    continue
                gen = pipe(prompt=C.PROMPT, negative_prompt=C.NEGATIVE, image=small, mask_image=msmall,
                           num_inference_steps=30, guidance_scale=7.5, strength=1.0, height=gh, width=gw,
                           generator=torch.Generator("cuda").manual_seed(2000 + seed)).images[0]
                full = src.copy()
                full[region] = np.array(gen.resize((W, H), Image.LANCZOS))[region]
                assert (full[~region] == src[~region]).all()
                Image.fromarray(full).save(path)
        print("rendered", p["key"], flush=True)


if __name__ == "__main__":
    main()
