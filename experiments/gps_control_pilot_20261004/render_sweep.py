"""Epsilon sweep for local GPS-conditioned regeneration (2026-10-05).

To measure mPL against epsilon as in Experiment C (mechanism-aware attacker, region channel), every image
needs one release per candidate location: the stage-3 region regenerated as at each of the 150 support
locations c''.  Arms: gps_knn (16 YFCC photos nearest to c'', IP-Adapter 0.6) and text_city (display
name in the prompt); one seed.  Same images, regions, prompt and sampler as stage 3.  The location-free
erase E is the stage-3 "none" render (seeds 21, 22), copied as <key>__erase__s<seed>.png.
gps_knn for all images is rendered before text_city, so one arm is complete first.
Writes RUNS/sweep.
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

import data  # noqa: E402  (experiments/mpl_eps_expmech)
from extract_v2_greedy import cue_list  # noqa: E402
from render import protected_region  # noqa: E402
from render_stage3 import IPA_SCALE, NEG, PROMPT, SEL  # noqa: E402

ARMS = ["gps_knn", "text_city"]
SEED = 21
K = 16


def knn_vectors(gallery):
    """gps_knn condition for every support location (as condition.py, for all 150)."""
    z = np.load(C.RUNS / "emb.npz")
    h, gps = z["h"], z["gps"]
    norm = float(np.median(np.linalg.norm(h, axis=1)))
    out = {}
    for g in gallery:
        knn = np.argsort(C.haversine_km(np.array(g["gps"])[None], gps))[:K]
        v = h[knn].mean(0)
        out[g["location_id"]] = v / np.linalg.norm(v) * norm
    return out


def main():
    src, out = C.RUNS / "stage3", C.RUNS / "sweep"
    out.mkdir(parents=True, exist_ok=True)
    gallery = json.loads(C.GALLERY.read_text(encoding="utf-8"))
    plan = json.loads((src / "plan.json").read_text(encoding="utf-8"))
    shutil.copy2(src / "plan.json", out / "plan.json")
    vec = knn_vectors(gallery)
    sel = json.loads(SEL.read_text(encoding="utf-8"))
    recs = {Path(r["image_id"]).stem: r for r in data.load_images()}
    jobs = []
    for p in plan:
        key = p["key"]
        for ref in ("B", "original"):
            shutil.copy2(src / f"{key}__{ref}__ref.png", out / f"{key}__{ref}__ref.png")
        for s in (21, 22):
            shutil.copy2(src / f"{key}_{p['targets'][0]}__none__s{s}.png", out / f"{key}__erase__s{s}.png")
        rec = recs[p["stem"]]
        cues = cue_list(rec)
        raw = np.zeros_like(cues[0]["raw"])
        for i in sel[p["stem"]]["cues"]:
            raw |= cues[i]["raw"]
        jobs.append((key, protected_region(raw)))
    pipe = StableDiffusionInpaintPipeline.from_pretrained(str(C.SD_INPAINT), torch_dtype=torch.float16, variant="fp16",
                                                          safety_checker=None, local_files_only=True).to("cuda")
    pipe.load_ip_adapter(str(C.IPA), subfolder="models", weight_name="ip-adapter_sd15.safetensors",
                         local_files_only=True)
    pipe.set_progress_bar_config(disable=True)
    for arm in ARMS:
        for key, region in jobs:
            B = np.array(Image.open(out / f"{key}__B__ref.png").convert("RGB"))
            H, W = region.shape
            s = 512 / max(W, H)
            gw, gh = int(round(W * s / 8)) * 8, int(round(H * s / 8)) * 8
            small = Image.fromarray(B).resize((gw, gh), Image.LANCZOS)
            msmall = Image.fromarray((region * 255).astype(np.uint8)).resize((gw, gh), Image.NEAREST)
            for g in gallery:
                loc = g["location_id"]
                path = out / f"{key}_{loc}__{arm}__s{SEED}.png"
                if path.exists():
                    continue
                if arm == "gps_knn":
                    v = torch.tensor(vec[loc], dtype=torch.float16, device="cuda")
                    pipe.set_ip_adapter_scale(IPA_SCALE)
                    where = ""
                else:
                    v = torch.zeros(1024, dtype=torch.float16, device="cuda")
                    pipe.set_ip_adapter_scale(0.0)
                    where = f", in {g['display_name']}"
                gen = pipe(prompt=PROMPT.format(where=where), negative_prompt=NEG, image=small, mask_image=msmall,
                           ip_adapter_image_embeds=[torch.stack([torch.zeros_like(v), v])[:, None, :]],
                           num_inference_steps=30, guidance_scale=7.5, strength=1.0, height=gh, width=gw,
                           generator=torch.Generator("cuda").manual_seed(SEED)).images[0]
                full = B.copy()
                full[region] = np.array(gen.resize((W, H), Image.LANCZOS))[region]
                Image.fromarray(full).save(path)
            print("rendered", arm, key, flush=True)


if __name__ == "__main__":
    main()
