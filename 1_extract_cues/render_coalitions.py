"""Step 2b: render the coalitions of the first-round game (players.py).

A coalition is a string of n characters in player order, 1 = kept, 0 = removed.  The removed players' regions
are united and inpainted exactly as in the cue-scale experiment (SD1.5 inpainting, location-free prompt,
30 steps, pasted back inside the removed area only), K = 4 inpaintings (seeds 0-3).
Writes RUNS/render/<key>/g<coalition>__inp_s<seed>.png.

  <uv python 3.12> render_coalitions.py [key ...]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
import common as C  # noqa: E402

C.activate("georanker")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from diffusers import StableDiffusionInpaintPipeline  # noqa: E402
from PIL import Image  # noqa: E402

from players import coalitions, load_players  # noqa: E402
from render import work_size  # noqa: E402
from segment import RUNS, original, photos  # noqa: E402

SEEDS = [0, 1, 2, 3]


def main(keys):
    plan = [p for p in photos() if not keys or p["key"] in keys]
    pipe = StableDiffusionInpaintPipeline.from_pretrained(str(C.SD_INPAINT), torch_dtype=torch.float16, variant="fp16",
                                                          safety_checker=None, local_files_only=True).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for p in plan:
        out = RUNS / "render" / p["key"]
        out.mkdir(parents=True, exist_ok=True)
        img = Image.open(original(p["key"])).convert("RGB")
        W, H = img.size
        src = np.array(img)
        labels, names = load_players(p["key"])
        gw, gh = work_size(W, H)
        small = img.resize((gw, gh), Image.LANCZOS)
        for z in coalitions(len(names)):
            paths = [out / f"g{z}__inp_s{s}.png" for s in SEEDS]
            if all(q.exists() for q in paths):
                continue
            region = np.isin(labels, [j for j, c in enumerate(z) if c == "0"])
            msmall = Image.fromarray((region * 255).astype(np.uint8)).resize((gw, gh), Image.NEAREST)
            gens = pipe(prompt=C.PROMPT, negative_prompt=C.NEGATIVE, image=small, mask_image=msmall,
                        num_inference_steps=30, guidance_scale=7.5, strength=1.0, height=gh, width=gw,
                        num_images_per_prompt=len(SEEDS),
                        generator=[torch.Generator("cuda").manual_seed(6000 + s) for s in SEEDS]).images
            for gen, path in zip(gens, paths):
                full = src.copy()
                full[region] = np.array(gen.resize((W, H), Image.LANCZOS))[region]
                Image.fromarray(full).save(path)
        print("rendered", p["key"], len(names), "players", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
