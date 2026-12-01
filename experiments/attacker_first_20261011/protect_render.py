"""Step 3a: protect the sensitive regions of the cue table (cue_table.py) by redrawing them as at a decoy place.

Protocol of the earlier protection experiment (gps_control_pilot_20261004/render_sweep.py, arm gps_knn),
with two changes that tie it to this framework: the protected region is the union of the photo's sensitive
regions in the cue table, and the decoy places are the photo's own candidate set of step 2 (true location,
8 rings x 8 bearings at 1-3000 km, 150 anchors).

Release for a decoy place c: the region is inpainted (SD1.5 inpainting + IP-Adapter 0.6, seed 21) with the mean
ViT-H embedding of the K = 16 public YFCC photos nearest to c.  Candidates with the same 16 neighbours get the
same release, so it is rendered once.  Erase E: the same inpainting with no place condition (seeds 21, 22).
The region is dilated by ~0.6% of the diagonal and gray-filled before inpainting, as in the earlier experiment.

Writes RUNS/protect/<key>/rel_<j>.png (j = first candidate with that neighbour set), erase_s21/22.png, map.json.

  <uv python 3.12> protect_render.py [key ...]
"""
import os
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cue_scale_pilot_20261005"))
import common as C  # noqa: E402

C.activate("georanker")
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from diffusers import StableDiffusionInpaintPipeline  # noqa: E402
from PIL import Image  # noqa: E402

from cue_table import load_table, sensitive_mask  # noqa: E402
from render import protected_region  # noqa: E402  (experiments/mpl_eps_expmech)
from segment import RUNS, original  # noqa: E402

EMB = Path(os.environ.get("GEOBAYES_RUNS", "D:/GeoBayes_runs")) / "gps_control_pilot_20261004/emb.npz"
IPA = next((C.HUB / "models--h94--IP-Adapter/snapshots").iterdir())
K, SEED, ERASE_SEEDS, IPA_SCALE = 16, 21, (21, 22), 0.6
PROMPT = "realistic photo, matching the surrounding scene and lighting"
NEG = "blurry, distorted, text, watermark, low quality, gray patch, collage"


def main(keys):
    table = [p for p in load_table() if not keys or p["key"] in keys]
    z = np.load(EMB)
    h, corpus = z["h"], z["gps"]
    norm = float(np.median(np.linalg.norm(h, axis=1)))
    pipe = StableDiffusionInpaintPipeline.from_pretrained(str(C.SD_INPAINT), torch_dtype=torch.float16, variant="fp16",
                                                          safety_checker=None, local_files_only=True).to("cuda")
    pipe.load_ip_adapter(str(IPA), subfolder="models", weight_name="ip-adapter_sd15.safetensors", local_files_only=True)
    pipe.set_progress_bar_config(disable=True)
    zero = torch.zeros(1024, dtype=torch.float16, device="cuda")
    for p in table:
        out = RUNS / "protect" / p["key"]
        out.mkdir(parents=True, exist_ok=True)
        img = np.array(Image.open(original(p["key"])).convert("RGB"))
        region = protected_region(sensitive_mask(p["key"]))
        B = img.copy()
        B[region] = 127
        H, W = region.shape
        s = 512 / max(W, H)
        gw, gh = int(round(W * s / 8)) * 8, int(round(H * s / 8)) * 8
        small = Image.fromarray(B).resize((gw, gh), Image.LANCZOS)
        msmall = Image.fromarray((region * 255).astype(np.uint8)).resize((gw, gh), Image.NEAREST)

        def render(v, scale, seed, path):
            if path.exists():
                return
            pipe.set_ip_adapter_scale(scale)
            gen = pipe(prompt=PROMPT, negative_prompt=NEG, image=small, mask_image=msmall,
                       ip_adapter_image_embeds=[torch.stack([torch.zeros_like(v), v])[:, None, :]],
                       num_inference_steps=30, guidance_scale=7.5, strength=1.0, height=gh, width=gw,
                       generator=torch.Generator("cuda").manual_seed(seed)).images[0]
            full = B.copy()
            full[region] = np.array(gen.resize((W, H), Image.LANCZOS))[region]
            Image.fromarray(full).save(path)

        gps, kind = C.candidates(*p["gps"])
        first, files = {}, []
        for j, g in enumerate(gps):
            knn = tuple(sorted(np.argsort(C.haversine_km(g[None], corpus))[:K].tolist()))
            first.setdefault(knn, j)
            files.append(f"rel_{first[knn]}.png")
        for knn, j in first.items():
            v = h[list(knn)].mean(0)
            render(torch.tensor(v / np.linalg.norm(v) * norm, dtype=torch.float16, device="cuda"), IPA_SCALE, SEED,
                   out / f"rel_{j}.png")
        for seed in ERASE_SEEDS:
            render(zero, 0.0, seed, out / f"erase_s{seed}.png")
        (out / "map.json").write_text(json.dumps(dict(files=files, region_fraction=float(region.mean()))), encoding="utf-8")
        print("rendered", p["key"], len(first), "distinct releases, region %.2f" % region.mean(), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
