"""Post-hoc check (after fixed_attacker.py): why does a frozen attacker's mPL not move with eps?

For a frozen attacker the mPL at eps is  sum_c W_eps(c | true) m(c),  m(c) = its mPL on the release drawn for
decoy c; eps only changes the weights.  So mPL can rise with eps only if releases with near decoys carry more
mPL than releases with far decoys.  This prints m(c) by distance of the decoy from the true place (face-value
reading, marginal prior), and next to it the signed shift toward the true place (true place against the ring at
100 km and at 3000 km, per 1000 km), median over the 92 photos.

  python check_fixed_by_decoy.py
"""
import numpy as np

from fixed_attacker import RUNS, fields, load_table

BINS = [(-1, 3.5, "within 3 km"), (3.5, 35, "3-30 km"), (35, 350, "30-300 km"), (350, 3500, "300-3000 km"), (3500, 1e9, "beyond 3000 km")]
rows = {b[2]: [] for b in BINS}
for p in load_table():
    f = RUNS / "protect_scores" / f"{p['key']}.npz"
    if not f.exists():
        continue
    z = np.load(f)
    D, lq0, F, _, _ = fields(z, False, True)
    kind = z["kind"]
    ia, ib = np.triu_indices(len(D), k=1)
    m = (np.abs(F[:, ia] - F[:, ib]) / (D[ia, ib] / 1000)).mean(1)
    s100 = (F[:, 0] - F[:, kind == "ring100"].mean(1)) / 0.1
    s3000 = (F[:, 0] - F[:, kind == "ring3000"].mean(1)) / 3.0
    for lo, hi, name in BINS:
        on = (D[0] > lo) & (D[0] <= hi)
        rows[name].append([m[on].mean(), s100[on].mean(), s3000[on].mean()])
print("| decoy | unsigned mPL, mean over all pairs | signed shift toward the true place vs 100 km away, per 1000 km | vs 3000 km away, per 1000 km |")
print("|---|---|---|---|")
for name, v in rows.items():
    a = np.median(np.array(v), 0)
    print(f"| {name} | {a[0]:.2f} | {a[1]:+.1f} | {a[2]:+.2f} |")
