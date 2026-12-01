"""Stage 3: regions that carry the location evidence.

Images: the first 12 (sorted by id) of the 42 images confirmed in the earlier Experiment C
(GeoRanker): a set of extracted cues covering <= 30% of the frame removes >= 50% of the true-city
evidence, also under a location-free re-render.  Region = union of those cue masks, dilated.
Fake targets: per image, the first two of (Bangkok, New York, Rome) farther than 1,000 km from the
true location (fixed rule, no look at outcomes).  Arms as before; 2 seeds.  Writes RUNS/stage3.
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

import data  # noqa: E402  (experiments/mpl_eps_expmech)
from extract_v2_greedy import cue_list  # noqa: E402
from render import protected_region  # noqa: E402

SEL = Path("D:/GeoBayes_runs/mpl_eps_expmech/c_select_geo/selection.json")
TARGET_ORDER = ["loc_0015", "loc_0080", "loc_0092"]
SEEDS = [21, 22]
IPA_SCALE = 0.6
PROMPT = "realistic photo, matching the surrounding scene and lighting{where}"
NEG = "blurry, distorted, text, watermark, low quality, gray patch, collage"


def main():
    out = C.RUNS / "stage3"
    out.mkdir(parents=True, exist_ok=True)
    gallery = json.loads(C.GALLERY.read_text(encoding="utf-8"))
    by_id = {g["location_id"]: g for g in gallery}
    cond = np.load(C.RUNS / "cond.npz")
    vec = dict(zip(cond["keys"], cond["vecs"]))
    sel = json.loads(SEL.read_text(encoding="utf-8"))
    stems = sorted(k for k, v in sel.items() if v.get("confirmed"))[:12]
    recs = {Path(r["image_id"]).stem: r for r in data.load_images()}
    pipe = StableDiffusionInpaintPipeline.from_pretrained(str(C.SD_INPAINT), torch_dtype=torch.float16, variant="fp16",
                                                          safety_checker=None, local_files_only=True).to("cuda")
    pipe.load_ip_adapter(str(C.IPA), subfolder="models", weight_name="ip-adapter_sd15.safetensors",
                         local_files_only=True)
    pipe.set_progress_bar_config(disable=True)
    plan = []
    for n, stem in enumerate(stems):
        rec = recs[stem]
        img = data.load_image(rec)
        cues = cue_list(rec)
        raw = np.zeros_like(cues[0]["raw"])
        for i in sel[stem]["cues"]:
            raw |= cues[i]["raw"]
        region = protected_region(raw)
        true = np.array([rec["lat"], rec["lon"]])
        tg = [t for t in TARGET_ORDER if C.haversine_km(true, np.array(by_id[t]["gps"])) > 1000][:2]
        key = f"i{n:02d}"
        W, H = img.size
        B = np.array(img).copy()
        B[region] = 127
        Image.fromarray(B).save(out / f"{key}__B__ref.png")
        img.save(out / f"{key}__original__ref.png")
        s = 512 / max(W, H)
        gw, gh = int(round(W * s / 8)) * 8, int(round(H * s / 8)) * 8
        small = Image.fromarray(B).resize((gw, gh), Image.LANCZOS)
        msmall = Image.fromarray((region * 255).astype(np.uint8)).resize((gw, gh), Image.NEAREST)
        for loc in tg:
            for arm in C.ARMS:
                for seed in SEEDS:
                    path = out / f"{key}_{loc}__{arm}__s{seed}.png"
                    if path.exists():
                        continue
                    if arm in ("gps_knn", "geoclip_soft", "geoclip_map"):
                        v = torch.tensor(vec[f"{loc}|{arm}"], dtype=torch.float16, device="cuda")
                        pipe.set_ip_adapter_scale(IPA_SCALE)
                    else:
                        v = torch.zeros(1024, dtype=torch.float16, device="cuda")
                        pipe.set_ip_adapter_scale(0.0)
                    where = f", in {by_id[loc]['display_name']}" if arm == "text_city" else ""
                    gen = pipe(prompt=PROMPT.format(where=where), negative_prompt=NEG, image=small, mask_image=msmall,
                               ip_adapter_image_embeds=[torch.stack([torch.zeros_like(v), v])[:, None, :]],
                               num_inference_steps=30, guidance_scale=7.5, strength=1.0, height=gh, width=gw,
                               generator=torch.Generator("cuda").manual_seed(seed)).images[0]
                    full = B.copy()
                    full[region] = np.array(gen.resize((W, H), Image.LANCZOS))[region]
                    assert np.array_equal(full[~region], B[~region])
                    Image.fromarray(full).save(path)
        plan.append(dict(key=key, stem=stem, true_label=rec["gt_label"], true_gps=true.tolist(), targets=tg,
                         region_fraction=float(region.mean()), cues=sel[stem]["cues"]))
        print("rendered", key, rec["gt_label"], "targets", tg, "region %.2f" % region.mean(), flush=True)
    (out / "plan.json").write_text(json.dumps(plan, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
