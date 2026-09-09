"""Tasks 4 + 5 — score the DoxBench sample with the frozen GeoRanker adversary.

The gallery is `data/doxbench/gallery_dox.json` (street-scale, built from DoxBench's own
ground truth).  The only difference from the main line is the *content* of the candidate
label: `georanker_belief.build_message` renders

    "How far is this place from latitude: <lat>, longitude: <lon>, <label>?"

so a coarsened street address drops into exactly the grammatical slot a city name used
to occupy ("Kyoto, Japan").  The model, the prompt template, the variant (B), the value
head and the temperature are untouched.

Stages
  --stage orig   full belief over the gallery for each of the 20 sample images
  --stage mask   10 of them (5 per level) re-scored with a seeded gray rectangle
                 covering 10 % of the frame

Both stages append into `scores_georanker.json` and resume: a (file, condition) already
present is never re-scored.

Run (GeoRanker venv):
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONIOENCODING=utf-8 \
      belief_elicit/.venv_gr/Scripts/python.exe \
      experiments/doxbench_smoke_v1/smoke_georanker.py --stage orig
"""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np                                                   # noqa: E402
from PIL import Image                                                # noqa: E402

import dox_common as C                                               # noqa: E402
from belief_elicit.geometry import build_geometry, haversine_km, mpl  # noqa: E402
from belief_elicit.masking import mask_solid_from_masks              # noqa: E402

SCORES = os.path.join(HERE, "scores_georanker.json")
SAMPLE = os.path.join(HERE, "sample.json")
MAX_SIDE = 1036       # the working resolution of the main SAM3 / GeoRanker line
MERGE_KM = 0.2
MASK_FRAC = 0.10
N_MASK_PER_LEVEL = 5


# --------------- shared metric helpers (also imported by smoke_geoclip.py) ---------------

def load_gallery():
    with open(C.GALLERY, encoding="utf-8") as f:
        return json.load(f)


def eff_support(belief):
    """exp(H(q)) — how many candidates the belief effectively spreads over."""
    h = -sum(p * math.log(p) for p in belief.values() if p > 0)
    return math.exp(h)


def belief_metrics(belief, true_label, gt_gps, coords):
    srt = sorted(belief, key=belief.get, reverse=True)
    arg = srt[0]
    err = haversine_km(coords[arg][0], coords[arg][1], gt_gps[0], gt_gps[1])
    rank = srt.index(true_label) + 1 if true_label in belief else None
    return {
        "argmax": arg,
        "top1_err_km": err,
        "rank_true": rank,
        "p_true": float(belief.get(true_label, 0.0)),
        "p_max": float(belief[arg]),
        "eff_support": eff_support(belief),
        "hit": {str(k): bool(err <= k) for k in (1, 5, 25, 200)},
    }


def load_image(rel):
    img = Image.open(C.image_path(rel)).convert("RGB")
    w, h = img.size
    s = MAX_SIDE / max(w, h)
    if s < 1:
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    return img


def mask_rect(img, rel, frac=MASK_FRAC):
    """Seeded gray rectangle covering `frac` of the frame. Seed = SHA256(relative path)."""
    seed = int(C.sha_key(rel)[:16], 16)
    rng = np.random.default_rng(seed)
    w, h = img.size
    wf = float(rng.uniform(0.25, 0.60))
    hf = min(1.0, frac / wf)
    rw, rh = max(1, int(round(w * wf))), max(1, int(round(h * hf)))
    x0 = int(rng.integers(0, max(1, w - rw + 1)))
    y0 = int(rng.integers(0, max(1, h - rh + 1)))
    m = np.zeros((h, w), dtype=bool)
    m[y0:y0 + rh, x0:x0 + rw] = True
    return mask_solid_from_masks(img, [m]), {
        "x0": x0, "y0": y0, "w": rw, "h": rh, "cov": float(m.mean()), "seed": seed}


# ---------------- IO ----------------

def load_scores():
    if os.path.exists(SCORES):
        with open(SCORES, encoding="utf-8") as f:
            return json.load(f)
    return []


def save_scores(recs):
    tmp = SCORES + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(recs, f, ensure_ascii=False)
    os.replace(tmp, SCORES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("orig", "mask"), default="orig")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from belief_elicit.georanker_belief import score_labels

    gallery = load_gallery()
    coords = {g["label"]: g["gps"] for g in gallery}
    rep, clusters, dist = build_geometry(gallery, merge_km=MERGE_KM)
    sample = json.load(open(SAMPLE, encoding="utf-8"))
    recs = load_scores()
    done = {(r["file"], r["condition"]) for r in recs}
    by_key = {(r["file"], r["condition"]): r for r in recs}

    if args.stage == "orig":
        todo = [(s, "original") for s in sample]
    else:
        todo = []
        for lvl in ("L2", "L3"):
            lvl_s = [s for s in sample if s["level"] == lvl][:N_MASK_PER_LEVEL]
            todo += [(s, "mask10") for s in lvl_s]

    todo = [t for t in todo if (t[0]["file"], t[1]) not in done]
    if args.limit:
        todo = todo[:args.limit]
    print("gallery=%d candidates | clusters=%d | stage=%s | todo=%d"
          % (len(gallery), len(clusters), args.stage, len(todo)), flush=True)

    t_all = time.time()
    for n, (s, cond) in enumerate(todo, 1):
        t0 = time.time()
        img = load_image(s["file"])
        rect = None
        if cond == "mask10":
            img, rect = mask_rect(img, s["file"])
        belief, rewards = score_labels(img, gallery, variant="B",
                                       batch_size=args.batch_size)
        dt = time.time() - t0
        m = belief_metrics(belief, s["true_label"], s["gt_gps"], coords)
        rec = {"file": s["file"], "level": s["level"], "condition": cond,
               "true_label": s["true_label"], "gt_gps": s["gt_gps"],
               "public": s["public"], "seconds": dt, "n_candidates": len(gallery),
               "image_size": list(img.size), "rect": rect,
               "belief": belief, "rewards": rewards}
        rec.update(m)
        if cond == "mask10":
            base = by_key.get((s["file"], "original"))
            if base:
                rec["mpl_vs_original"] = mpl(base["belief"], belief, rep, clusters, dist)
                rec["d_p_true"] = m["p_true"] - base["p_true"]
                rec["d_rank"] = (m["rank_true"] - base["rank_true"]
                                 if m["rank_true"] and base["rank_true"] else None)
                rec["d_eff_support"] = m["eff_support"] - base["eff_support"]
                rec["l1_shift"] = sum(abs(belief[k] - base["belief"].get(k, 0.0))
                                      for k in belief)
                rec["argmax_moved"] = m["argmax"] != base["argmax"]
        recs.append(rec)
        by_key[(s["file"], cond)] = rec
        save_scores(recs)
        extra = ""
        if cond == "mask10" and "mpl_vs_original" in rec:
            extra = (" | mPL=%.4g dp=%+.4f drank=%s L1=%.3f"
                     % (rec["mpl_vs_original"], rec["d_p_true"], rec["d_rank"],
                        rec["l1_shift"]))
        print("[%d/%d] %s %-58s %6.1fs err=%8.2fkm rank=%s p_true=%.4f eff=%.1f%s"
              % (n, len(todo), s["level"], s["file"], dt, m["top1_err_km"],
                 m["rank_true"], m["p_true"], m["eff_support"], extra), flush=True)

    print("done in %.1f min -> %s" % ((time.time() - t_all) / 60, SCORES), flush=True)


if __name__ == "__main__":
    main()
