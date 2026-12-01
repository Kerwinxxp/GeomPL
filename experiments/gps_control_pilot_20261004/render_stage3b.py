"""Stage 3b: same images, regions, targets and seeds as stage 3, with a stronger condition:
the public cue category in the prompt and IP-Adapter scale 1.0.  Separates "the condition is too
weak" from "a local region cannot carry much new location evidence".  Writes RUNS/stage3b.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

C.activate("georanker")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from diffusers import StableDiffusionInpaintPipeline  # noqa: E402
from PIL import Image  # noqa: E402

import data  # noqa: E402
from extract_v2_greedy import cue_list  # noqa: E402
from render import protected_region  # noqa: E402

PHRASE = {"sky/weather": "sky", "vegetation": "trees and plants", "landmarks/buildings": "buildings",
          "architecture": "buildings", "road/infrastructure": "street and road", "text/signage": "a shop sign",
          "terrain/water": "landscape and water", "commercial/cultural": "a storefront",
          "people/clothing": "people", "other": "everyday objects"}
ARMS = ["none", "text_city", "gps_knn", "geoclip_soft"]
SEEDS = [21, 22]
NEG = "blurry, distorted, watermark, low quality, gray patch, collage"


def main():
    src, out = C.RUNS / "stage3", C.RUNS / "stage3b"
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads((src / "plan.json").read_text(encoding="utf-8"))
    shutil.copy2(src / "plan.json", out / "plan.json")
    by_id = {g["location_id"]: g for g in json.loads(C.GALLERY.read_text(encoding="utf-8"))}
    cond = np.load(C.RUNS / "cond.npz")
    vec = dict(zip(cond["keys"], cond["vecs"]))
    recs = {Path(r["image_id"]).stem: r for r in data.load_images()}
    pipe = StableDiffusionInpaintPipeline.from_pretrained(str(C.SD_INPAINT), torch_dtype=torch.float16, variant="fp16",
                                                          safety_checker=None, local_files_only=True).to("cuda")
    pipe.load_ip_adapter(str(C.IPA), subfolder="models", weight_name="ip-adapter_sd15.safetensors",
                         local_files_only=True)
    pipe.set_progress_bar_config(disable=True)
    for p in plan:
        for ref in ("B", "original"):
            shutil.copy2(src / f"{p['key']}__{ref}__ref.png", out / f"{p['key']}__{ref}__ref.png")
        rec = recs[p["stem"]]
        img = data.load_image(rec)
        cues = cue_list(rec)
        raw = np.zeros_like(cues[0]["raw"])
        cats = []
        for i in p["cues"]:
            raw |= cues[i]["raw"]
            ph = PHRASE.get(cues[i]["category"], "everyday objects")
            if ph not in cats:
                cats.append(ph)
        region = protected_region(raw)
        B = np.array(Image.open(src / f"{p['key']}__B__ref.png").convert("RGB"))
        W, H = img.size
        s = 512 / max(W, H)
        gw, gh = int(round(W * s / 8)) * 8, int(round(H * s / 8)) * 8
        small = Image.fromarray(B).resize((gw, gh), Image.LANCZOS)
        msmall = Image.fromarray((region * 255).astype(np.uint8)).resize((gw, gh), Image.NEAREST)
        for loc in p["targets"]:
            for arm in ARMS:
                for seed in SEEDS:
                    path = out / f"{p['key']}_{loc}__{arm}__s{seed}.png"
                    if path.exists():
                        continue
                    if arm in ("gps_knn", "geoclip_soft"):
                        v = torch.tensor(vec[f"{loc}|{arm}"], dtype=torch.float16, device="cuda")
                        pipe.set_ip_adapter_scale(1.0)
                    else:
                        v = torch.zeros(1024, dtype=torch.float16, device="cuda")
                        pipe.set_ip_adapter_scale(0.0)
                    where = f", in {by_id[loc]['display_name']}" if arm == "text_city" else ""
                    prompt = ", ".join(cats) + where + ", realistic photo, matching the surrounding scene"
                    gen = pipe(prompt=prompt, negative_prompt=NEG, image=small, mask_image=msmall,
                               ip_adapter_image_embeds=[torch.stack([torch.zeros_like(v), v])[:, None, :]],
                               num_inference_steps=30, guidance_scale=7.5, strength=1.0, height=gh, width=gw,
                               generator=torch.Generator("cuda").manual_seed(seed)).images[0]
                    full = B.copy()
                    full[region] = np.array(gen.resize((W, H), Image.LANCZOS))[region]
                    Image.fromarray(full).save(path)
        print("rendered", p["key"], cats, flush=True)


if __name__ == "__main__":
    main()
