"""Pick the pilot images, their cue regions and equal-area null regions; pick calibration images.

Outcome-blind: images are taken in SHA256 order of their id among those with at least
N_CUES usable cues; no attacker score is looked at.  A usable cue is a maskable SAM3 cue whose
dilated region covers 1-35% of the frame; cues are taken largest first, skipping any that
overlaps an already chosen one by more than 30% of the smaller region; the union of the
chosen regions must stay below 60% of the frame.

Null region for cue k: the same region shape translated to the position (of 200 random
offsets) that overlaps the union of all SAM3 cue masks least, so it has exactly the cue's area
and shape but sits on non-cue content.

Writes RUNS/plan.json, RUNS/masks/<key>.npz (regions r0.., nulls n0..), RUNS/calib.json.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

C.activate("georanker")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from cue_extract.common import cue_masks  # noqa: E402
from render import protected_region  # noqa: E402  (mpl_eps_expmech: dilation by 0.6% of the diagonal)


def translate(mask, dy, dx):
    out = np.zeros_like(mask)
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    ys, xs = ys + dy, xs + dx
    if ys.min() < 0 or xs.min() < 0 or ys.max() >= H or xs.max() >= W:
        return None
    out[ys, xs] = True
    return out


def null_region(region, avoid, rng):
    H, W = region.shape
    ys, xs = np.nonzero(region)
    best, best_ov = None, np.inf
    for _ in range(200):
        dy = int(rng.integers(-ys.min(), H - ys.max()))
        dx = int(rng.integers(-xs.min(), W - xs.max()))
        m = translate(region, dy, dx)
        if m is None:
            continue
        ov = (m & avoid).sum() / m.sum()
        if ov < best_ov:
            best, best_ov = m, ov
    return best, float(best_ov)


def main():
    out = C.RUNS
    (out / "masks").mkdir(parents=True, exist_ok=True)
    recs = {json.loads(l)["image_id"]: json.loads(l) for l in C.IMAGES.read_text(encoding="utf-8").splitlines()}
    plan = []
    for iid in C.sha_order(list(recs), "cue_scale_pilot"):
        got = cue_masks(str(C.SAM3 / (iid + ".json")))
        if got is None:
            continue
        cues, cats, masks, (W, H) = got
        allcue = np.zeros((H, W), bool)
        for m in masks:
            allcue |= m
        cand = []
        for c, cat, m in zip(cues, cats, masks):
            reg = protected_region(m)
            if 0.01 <= reg.mean() <= 0.35:
                cand.append(dict(name=c, category=cat or "other", region=reg))
        cand.sort(key=lambda d: -d["region"].sum())
        chosen = []
        for d in cand:
            if all((d["region"] & e["region"]).sum() <= 0.3 * min(d["region"].sum(), e["region"].sum())
                   for e in chosen):
                chosen.append(d)
            if len(chosen) == C.N_CUES:
                break
        if len(chosen) < C.N_CUES:
            continue
        union = np.logical_or.reduce([d["region"] for d in chosen])
        if union.mean() >= 0.60:
            continue
        rng = np.random.default_rng(int.from_bytes(iid.encode()[:8], "little"))
        avoid = allcue | union
        arrays, nulls = {}, []
        for k, d in enumerate(chosen):
            arrays[f"r{k}"] = d["region"]
            nm, ov = null_region(d["region"], avoid, rng)
            arrays[f"n{k}"] = nm
            nulls.append(ov)
        key = iid.split("_")[0]
        np.savez_compressed(out / "masks" / f"{key}.npz", **arrays)
        r = recs[iid]
        plan.append(dict(key=key, image_id=iid, path=str(C.ROOT / r["path"]), size=[W, H],
                         gps=[r["lat"], r["lon"]],
                         cues=[dict(name=d["name"], category=d["category"], frac=float(d["region"].mean()))
                               for d in chosen],
                         union_frac=float(union.mean()), null_overlap=nulls))
        print(key, [(d["category"], d["name"], round(float(d["region"].mean()), 3)) for d in chosen],
              "null overlap", [round(v, 2) for v in nulls], flush=True)
        if len(plan) == C.N_IMAGES:
            break
    (out / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")

    # calibration: 100 YFCC4k photos (disjoint from im2gps3k), SHA256 order of the file name
    rows = {}
    with open(C.YFCC_META, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p = C.YFCC_DIR / row["IMG_ID"]
            if p.exists():
                rows[row["IMG_ID"]] = [float(row["LAT"]), float(row["LON"])]
    calib = [dict(key=Path(i).stem, path=str(C.YFCC_DIR / i), gps=rows[i])
             for i in C.sha_order(list(rows), "cue_scale_calib")[:100]]
    (out / "calib.json").write_text(json.dumps(calib, indent=1), encoding="utf-8")
    print(len(plan), "pilot images,", len(calib), "calibration images")


if __name__ == "__main__":
    main()
