"""Stage 1: full-frame generation per (target Z, arm, seed) with SD1.5 inpainting + IP-Adapter.

A fully masked mid-gray canvas makes the inpainting model a text/image-conditioned generator, so
the same model is reused for the local-region stage.  Every arm uses the identical pipeline; the
non-image arms run with IP-Adapter scale 0.  Writes RUNS/stage1/<loc>__<arm>__s<seed>.png.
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

PROMPT = "a travel photo taken outdoors{where}, realistic, daytime, high quality"
NEG = "blurry, distorted, text, watermark, low quality, painting"
SEEDS = [11, 12]
IPA_SCALE = 0.7


def main():
    out = C.RUNS / "stage1"
    out.mkdir(parents=True, exist_ok=True)
    cond = json.loads((C.RUNS / "cond.json").read_text(encoding="utf-8"))
    z = np.load(C.RUNS / "cond.npz")
    vec = dict(zip(z["keys"], z["vecs"]))
    pipe = StableDiffusionInpaintPipeline.from_pretrained(str(C.SD_INPAINT), torch_dtype=torch.float16, variant="fp16",
                                                          safety_checker=None, local_files_only=True).to("cuda")
    pipe.load_ip_adapter(str(C.IPA), subfolder="models", weight_name="ip-adapter_sd15.safetensors",
                         local_files_only=True)
    pipe.set_progress_bar_config(disable=True)
    canvas = Image.new("RGB", (512, 512), (127, 127, 127))
    mask = Image.new("L", (512, 512), 255)
    log = []
    for ti, t in enumerate(cond["targets"]):
        for arm in C.ARMS:
            for seed in SEEDS:
                path = out / f"{t['location_id']}__{arm}__s{seed}.png"
                if path.exists():
                    continue
                if arm in ("gps_knn", "geoclip_soft", "geoclip_map"):
                    v = torch.tensor(vec[f"{t['location_id']}|{arm}"], dtype=torch.float16, device="cuda")
                    pipe.set_ip_adapter_scale(IPA_SCALE)
                else:
                    v = torch.zeros(1024, dtype=torch.float16, device="cuda")
                    pipe.set_ip_adapter_scale(0.0)
                embeds = [torch.stack([torch.zeros_like(v), v])[:, None, :]]          # (neg, pos) x 1 image
                where = f" in {t['name']}" if arm == "text_city" else ""
                # the null arm has no Z; give each of its images its own seed so they are 24 distinct samples
                s = seed + 100 * ti if arm == "none" else seed
                img = pipe(prompt=PROMPT.format(where=where), negative_prompt=NEG, image=canvas, mask_image=mask,
                           ip_adapter_image_embeds=embeds, num_inference_steps=30, guidance_scale=7.5,
                           strength=1.0, height=512, width=512,
                           generator=torch.Generator("cuda").manual_seed(s)).images[0]
                img.save(path)
                log.append(dict(file=path.name, location_id=t["location_id"], arm=arm, seed=s,
                                prompt=PROMPT.format(where=where), ip_adapter_scale=IPA_SCALE if v.any() else 0.0))
        print("rendered", t["location_id"], t["name"], flush=True)
    old = json.loads((out / "render_log.json").read_text(encoding="utf-8")) if (out / "render_log.json").exists() else []
    (out / "render_log.json").write_text(json.dumps(old + log, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
