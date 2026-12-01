"""Stage 2: local regeneration inside the fixed public background of the two dev images.

Public inputs only: the erased background B, the edit region, the object category and Z.
Two region choices:
  sil  the previous run's allowed-edit region F (object silhouette plus a 2-px band)
  box  the bounding box of F, enlarged by 8 px (a coarser public region; the model decides the shape)
Arms as in stage 1.  The generated crop is pasted back inside the region only; every pixel
outside the region equals B.  The previous run's FLUX outputs, B and the original
(evaluation only) are copied in for scoring with the same scorers.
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
from PIL import Image, ImageFilter  # noqa: E402

PREV = C.ROOT / "output/sam3_object_reference_20261004"
ORIG = C.ROOT / "output/sam3_target_validation_20261004/evaluation_only"
CASES = [("holdout01", "loc_0080", "new_york"), ("holdout01", "loc_0092", "rome"), ("holdout02", "loc_0015", "bangkok")]
CATEGORY = {"holdout01": "a gilded figurine", "holdout02": "a stone tower"}
SEEDS = [2026100400, 2026100401, 2026100402]
IPA_SCALE = 0.6
NEG = "blurry, distorted, text, watermark, low quality, gray patch, collage"


def region(case, kind):
    f = np.array(Image.open(PREV / f"assets/{case}/allowed_edit_mask.png")) > 0
    if kind == "sil":
        return f
    ys, xs = np.where(f)
    m = np.zeros_like(f)
    m[max(ys.min() - 8, 0):ys.max() + 9, max(xs.min() - 8, 0):xs.max() + 9] = True
    return m


def crop_box(mask, pad=0.35):
    ys, xs = np.where(mask)
    h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    cy, cx = (ys.max() + ys.min()) / 2, (xs.max() + xs.min()) / 2
    side_h, side_w = h * (1 + 2 * pad), w * (1 + 2 * pad)
    H, W = mask.shape
    x0, x1 = int(max(cx - side_w / 2, 0)), int(min(cx + side_w / 2, W))
    y0, y1 = int(max(cy - side_h / 2, 0)), int(min(cy + side_h / 2, H))
    return x0, y0, x1, y1


def main():
    out = C.RUNS / "stage2"
    out.mkdir(parents=True, exist_ok=True)
    cond = np.load(C.RUNS / "cond.npz")
    vec = dict(zip(cond["keys"], cond["vecs"]))
    names = {t["location_id"]: t["name"] for t in json.loads((C.RUNS / "cond.json").read_text(encoding="utf-8"))["targets"]}
    # reference images for scoring: B, original (evaluation only), previous FLUX outputs
    for case in ("holdout01", "holdout02"):
        shutil.copy2(PREV / f"assets/{case}/erased_context.png", out / f"{case}__B__ref.png")
        shutil.copy2(ORIG / f"{case}/original.png", out / f"{case}__original__ref.png")
    for case, loc, tag in CASES:
        for k, seed in enumerate(SEEDS, 1):
            for arm in ("context_reference", "object_reference"):
                src = PREV / f"render/{case}_{tag}/{case}_{tag}__seed0{k}__{arm}/final.png"
                shutil.copy2(src, out / f"{case}_{loc}__flux_{arm.split('_')[0]}__s{seed}.png")
    pipe = StableDiffusionInpaintPipeline.from_pretrained(str(C.SD_INPAINT), torch_dtype=torch.float16, variant="fp16",
                                                          safety_checker=None, local_files_only=True).to("cuda")
    pipe.load_ip_adapter(str(C.IPA), subfolder="models", weight_name="ip-adapter_sd15.safetensors",
                         local_files_only=True)
    pipe.set_progress_bar_config(disable=True)
    log = []
    for case, loc, _ in CASES:
        B = Image.open(PREV / f"assets/{case}/erased_context.png").convert("RGB")
        for kind in ("sil", "box"):
            m = region(case, kind)
            x0, y0, x1, y1 = crop_box(m)
            cw, ch = x1 - x0, y1 - y0
            s = 512 / max(cw, ch)
            gw, gh = int(round(cw * s / 8)) * 8, int(round(ch * s / 8)) * 8
            crop = B.crop((x0, y0, x1, y1)).resize((gw, gh), Image.LANCZOS)
            mcrop = Image.fromarray((m[y0:y1, x0:x1] * 255).astype(np.uint8)).resize((gw, gh), Image.NEAREST)
            mcrop = mcrop.filter(ImageFilter.MaxFilter(5))           # cover resize rounding at the border
            for arm in C.ARMS:
                for seed in SEEDS:
                    path = out / f"{case}_{loc}__{arm}-{kind}__s{seed}.png"
                    if path.exists():
                        continue
                    if arm in ("gps_knn", "geoclip_soft", "geoclip_map"):
                        v = torch.tensor(vec[f"{loc}|{arm}"], dtype=torch.float16, device="cuda")
                        pipe.set_ip_adapter_scale(IPA_SCALE)
                    else:
                        v = torch.zeros(1024, dtype=torch.float16, device="cuda")
                        pipe.set_ip_adapter_scale(0.0)
                    prompt = CATEGORY[case] + (f" in {names[loc]}" if arm == "text_city" else "") + \
                        ", realistic photo, matching the surrounding scene and lighting"
                    gen = pipe(prompt=prompt, negative_prompt=NEG, image=crop, mask_image=mcrop,
                               ip_adapter_image_embeds=[torch.stack([torch.zeros_like(v), v])[:, None, :]],
                               num_inference_steps=30, guidance_scale=7.5, strength=1.0, height=gh, width=gw,
                               generator=torch.Generator("cuda").manual_seed(seed)).images[0]
                    gen = np.array(gen.resize((cw, ch), Image.LANCZOS))
                    full = np.array(B).copy()
                    reg = m[y0:y1, x0:x1]
                    full[y0:y1, x0:x1][reg] = gen[reg]
                    assert np.array_equal(full[~m], np.array(B)[~m]), "pixels outside the region changed"
                    Image.fromarray(full).save(path)
                    log.append(dict(file=path.name, case=case, target=loc, arm=arm, region=kind, seed=seed,
                                    prompt=prompt, crop_xyxy=[x0, y0, x1, y1], gen_size=[gw, gh],
                                    region_fraction=float(m.mean())))
            print("rendered", case, loc, kind, flush=True)
    (out / "render_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
