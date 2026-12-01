"""Render every removal state of the pilot images.

States per image (cue regions r0..r2 and their equal-area nulls n0..n2):
  r0 r1 r2           single cues, inpainted with seeds SEEDS_SINGLE (two K=4 halves)
  r01 r02 r12 r012   coalitions (for Shapley / in-context vs isolated), seeds SEEDS_OTHER
  n0 n1 n2           null regions, seeds SEEDS_OTHER
Each state also gets a gray fill (value 127).  Inpainting: SD1.5 inpainting, a location-free
prompt, the union region at work resolution, pasted back inside the region only (pixels
outside are unchanged, asserted).  Writes RUNS/render/<key>/<state>__{gray|inp_s<seed>}.png and
<key>/original.png, all in the SAM3 frame.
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

STATES = {"r0": C.SEEDS_SINGLE, "r1": C.SEEDS_SINGLE, "r2": C.SEEDS_SINGLE,
          "r01": C.SEEDS_OTHER, "r02": C.SEEDS_OTHER, "r12": C.SEEDS_OTHER, "r012": C.SEEDS_OTHER,
          "n0": C.SEEDS_OTHER, "n1": C.SEEDS_OTHER, "n2": C.SEEDS_OTHER}


def state_mask(masks, state):
    kind, idx = state[0], state[1:]
    return np.logical_or.reduce([masks[f"{kind}{i}"] for i in idx])


def main():
    plan = json.loads((C.RUNS / "plan.json").read_text(encoding="utf-8"))
    pipe = StableDiffusionInpaintPipeline.from_pretrained(str(C.SD_INPAINT), torch_dtype=torch.float16, variant="fp16",
                                                          safety_checker=None, local_files_only=True).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for p in plan:
        out = C.RUNS / "render" / p["key"]
        out.mkdir(parents=True, exist_ok=True)
        W, H = p["size"]
        img = Image.open(p["path"]).convert("RGB")
        if img.size != (W, H):
            img = img.resize((W, H), Image.BICUBIC)
        img.save(out / "original.png")
        src = np.array(img)
        masks = dict(np.load(C.RUNS / "masks" / f"{p['key']}.npz"))
        gw, gh = work_size(W, H)
        small = img.resize((gw, gh), Image.LANCZOS)
        for state, seeds in STATES.items():
            region = state_mask(masks, state)
            g = src.copy()
            g[region] = 127
            Image.fromarray(g).save(out / f"{state}__gray.png")
            msmall = Image.fromarray((region * 255).astype(np.uint8)).resize((gw, gh), Image.NEAREST)
            for seed in seeds:
                path = out / f"{state}__inp_s{seed}.png"
                if path.exists():
                    continue
                gen = pipe(prompt=C.PROMPT, negative_prompt=C.NEGATIVE, image=small, mask_image=msmall,
                           num_inference_steps=30, guidance_scale=7.5, strength=1.0, height=gh, width=gw,
                           generator=torch.Generator("cuda").manual_seed(1000 + seed)).images[0]
                full = src.copy()
                full[region] = np.array(gen.resize((W, H), Image.LANCZOS))[region]
                assert (full[~region] == src[~region]).all()
                Image.fromarray(full).save(path)
        print("rendered", p["key"], flush=True)


if __name__ == "__main__":
    main()
