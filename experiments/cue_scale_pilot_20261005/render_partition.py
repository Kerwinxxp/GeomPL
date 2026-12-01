"""Item 5: render the KernelSHAP coalitions of partition.py.  For coalition z, the segments with
z = False are removed (union dilated as for cue regions) and inpainted as everywhere else in this
experiment; K = SEEDS_PART inpaintings per coalition.  Writes RUNS/render_part/<key>/c<i>__inp_s<seed>.png.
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

from render import protected_region, work_size  # noqa: E402

SEEDS_PART = [0, 1]


def main():
    plan = json.loads((C.RUNS / "plan.json").read_text(encoding="utf-8"))
    pipe = StableDiffusionInpaintPipeline.from_pretrained(str(C.SD_INPAINT), torch_dtype=torch.float16, variant="fp16",
                                                          safety_checker=None, local_files_only=True).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for p in plan:
        out = C.RUNS / "render_part" / p["key"]
        out.mkdir(parents=True, exist_ok=True)
        W, H = p["size"]
        img = Image.open(C.RUNS / "render" / p["key"] / "original.png").convert("RGB")
        src = np.array(img)
        part = np.load(C.RUNS / "partition" / f"{p['key']}.npz")
        labels, Z = part["labels"], part["Z"]
        gw, gh = work_size(W, H)
        small = img.resize((gw, gh), Image.LANCZOS)
        for i, z in enumerate(Z):
            region = protected_region(~np.isin(labels, np.flatnonzero(z)))
            msmall = Image.fromarray((region * 255).astype(np.uint8)).resize((gw, gh), Image.NEAREST)
            for seed in SEEDS_PART:
                path = out / f"c{i:02d}__inp_s{seed}.png"
                if path.exists():
                    continue
                gen = pipe(prompt=C.PROMPT, negative_prompt=C.NEGATIVE, image=small, mask_image=msmall,
                           num_inference_steps=30, guidance_scale=7.5, strength=1.0, height=gh, width=gw,
                           generator=torch.Generator("cuda").manual_seed(3000 + seed)).images[0]
                full = src.copy()
                full[region] = np.array(gen.resize((W, H), Image.LANCZOS))[region]
                assert (full[~region] == src[~region]).all()
                Image.fromarray(full).save(path)
        print("rendered", p["key"], flush=True)


if __name__ == "__main__":
    main()
