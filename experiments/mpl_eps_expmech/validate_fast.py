"""Check georanker_fast against the reference GeoRanker scorer on a few real images.

Writes RUNS/validate_fast.json with per-image max |reward diff|, max |prob diff|,
Spearman rank correlation and argmax agreement, plus the speed-up.
Run: <python3.12> experiments/mpl_eps_expmech/validate_fast.py [--n 3]
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime  # noqa: E402

runtime.activate("georanker")

import numpy as np  # noqa: E402
import torch  # noqa: E402

import data  # noqa: E402
from belief_elicit.georanker_belief import score_rewards  # noqa: E402
from georanker_fast import score_gallery  # noqa: E402


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args()
    gallery = data.load_gallery()
    rows = []
    for rec in data.load_images()[: args.n]:
        img = data.load_image(rec)
        t = time.time()
        ref = score_rewards(img, [g["gps"] for g in gallery], [g["label"] for g in gallery], batch_size=8)
        t_ref = time.time() - t
        t = time.time()
        fast = score_gallery(img, gallery)
        torch.cuda.synchronize()
        t_fast = time.time() - t
        ref, fast = np.array(ref), np.array(fast)
        pr, pf = np.exp(ref - ref.max()), np.exp(fast - fast.max())
        pr, pf = pr / pr.sum(), pf / pf.sum()
        row = dict(image_id=rec["image_id"], max_abs_reward_diff=float(np.abs(ref - fast).max()),
                   max_abs_prob_diff=float(np.abs(pr - pf).max()),
                   max_abs_logprob_diff=float(np.abs(np.log(pr) - np.log(pf)).max()),
                   spearman=spearman(ref, fast), argmax_equal=bool(ref.argmax() == fast.argmax()),
                   seconds_ref=t_ref, seconds_fast=t_fast)
        print(json.dumps(row), flush=True)
        rows.append(row)
    runtime.RUNS.mkdir(parents=True, exist_ok=True)
    (runtime.RUNS / "validate_fast.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
