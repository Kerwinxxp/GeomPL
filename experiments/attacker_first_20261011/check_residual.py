"""Check of the residual in protect_model_read.py: at very small eps the redrawn regions still add evidence for
the true place.  Is that because some decoys are near the true place (the decoy set contains the true place and
rings around it), or do releases drawn for far decoys also point at the true place?

For every release, the evidence it adds for the true place against the ring at r km (as protect_model_read.py),
grouped by the distance of its decoy from the true place.  Existing scores only.

  python check_residual.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cue_scale_pilot_20261005"))
import common as C  # noqa: E402

sys.path.insert(0, str(HERE))
from cue_table import load_table  # noqa: E402
from segment import RUNS  # noqa: E402

TAU = 1.33
R = np.array(C.RADII)
NR = 1 + len(C.RADII) * C.BEARINGS
BINS = [(0, 0.5, "the true place"), (0.5, 35, "1-30 km"), (35, 350, "100-300 km"), (350, 3500, "1000-3000 km"),
        (3500, 8000, "anchors 3500-8000 km"), (8000, 30000, "anchors beyond 8000 km")]


def main():
    acc = {b[2]: [] for b in BINS}
    orig, share = [], {b[2]: [] for b in BINS}
    for p in load_table():
        z = np.load(RUNS / "protect_scores" / f"{p['key']}.npz")
        lp = {f: C.logsoftmax(s / TAU) for f, s in zip(z["files"], z["scores"])}
        kind = list(z["kind"])
        dist = C.haversine_km(z["gps"][0], z["gps"])
        lqE = C.logsoftmax(np.mean([lp["erase_s21.png"], lp["erase_s22.png"]], 0))
        rings = [np.array([k == f"ring{r}" for k in kind[:NR]]) for r in R]
        prof = lambda F: np.array([F[0] - F[:NR][m].mean() for m in rings])  # noqa: E731
        T = np.array([prof(lp[f] - lqE) for f in z["release"]])          # (decoy, scale)
        orig.append(prof(lp["original.png"] - lqE))
        for lo, hi, name in BINS:
            m = (dist >= lo) & (dist < hi)
            share[name].append(m.mean())
            if m.any():
                acc[name].append(T[m].mean(0))
    base = np.sum(orig, 0)
    rng = np.random.default_rng(0)
    print("evidence the redrawn regions add for the true place, mean over the decoys of the group, summed over photos,")
    print("as % of the same regions in the original photo; [95% CI, bootstrap over photos]")
    print("decoy group (share of the decoy set) | " + " | ".join(f"{r} km" for r in R))
    for lo, hi, name in BINS:
        A, O = np.array(acc[name]), np.array(orig)[:len(acc[name])]
        est = 100 * A.sum(0) / base
        idx = rng.integers(0, len(A), (2000, len(A)))
        bs = 100 * A[idx].sum(1) / np.array(orig)[idx].sum(1)
        lo_, hi_ = np.percentile(bs, [2.5, 97.5], 0)
        print(f"{name} ({100 * np.mean(share[name]):.0f}%) | " + " | ".join(f"{e:.0f} [{a:.0f}, {b:.0f}]" for e, a, b in zip(est, lo_, hi_)))


if __name__ == "__main__":
    main()
