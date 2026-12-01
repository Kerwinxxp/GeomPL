"""Post-hoc checks for the design of a noise step that destroys evidence progressively (2026-10-13).

Existing scores only (protect_scores, 92 photos).  Unsigned mean-pair mPL in nats / 1000 km, median over photos.
  1  two place-free redraws of the same photo that differ only in the seed (erase_s21 vs erase_s22)
  2  where the mean-pair mPL of a release comes from, by distance between the two places of the pair
  3  two releases of the same photo (same seed), by how many of their 16 conditioning photos they share
"""
import os
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cue_scale_pilot_20261005"))
import common as C

from fixed_attacker import RUNS, fields, load_table
from protect_model_read import TAU

corpus = np.load(Path(os.environ.get("GEOBAYES_RUNS", "D:/GeoBayes_runs")) / "gps_control_pilot_20261004/emb.npz")["gps"]
print("public photos used for conditioning:", len(corpus))
BANDS = [(0, 10, "under 10 km"), (10, 100, "10-100 km"), (100, 1000, "100-1000 km"), (1000, 1e9, "over 1000 km")]
OV = [(16, 16, "16 of 16 (same file)"), (12, 15, "12-15"), (6, 11, "6-11"), (1, 5, "1-5"), (0, 0, "none")]
seed, band, ov, radius = [], {b[2]: [] for b in BANDS}, {o[2]: [] for o in OV}, []
rng = np.random.default_rng(0)
for p in load_table():
    f = RUNS / "protect_scores" / f"{p['key']}.npz"
    if not f.exists():
        continue
    z = np.load(f)
    lp = {n: C.logsoftmax(s / TAU) for n, s in zip(z["files"], z["scores"])}
    D, lq0, F, _, _ = fields(z, False, True)
    ia, ib = np.triu_indices(len(D), k=1)
    d = D[ia, ib] / 1000
    e = lp["erase_s21.png"] - lp["erase_s22.png"]
    seed.append((np.abs(e[ia] - e[ib]) / d).mean())
    anc = np.flatnonzero(z["kind"] == "anchor")
    per = np.abs(F[anc][:, ia] - F[anc][:, ib])                       # nats, releases of far decoys
    tot = (per / d).mean()
    for lo, hi, name in BANDS:
        on = (d * 1000 > lo) & (d * 1000 <= hi)
        band[name].append([on.mean(), per[:, on].mean(), (per[:, on] / d[on]).mean(), (per[:, on] / d[on]).sum() / per.shape[0] / len(d) / tot])
    dist = C.haversine_km(z["gps"][:, None, :], corpus[None, :, :])
    knn = np.argsort(dist, 1)[:, :16]
    radius.append(np.median(np.take_along_axis(dist, knn, 1)[:, -1]))
    sets = [set(k) for k in knn.tolist()]
    R = F                                                             # fields of all releases, same prior
    pairs = rng.integers(0, len(R), (4000, 2))
    acc = {o[2]: [] for o in OV}
    for a, b in pairs:
        if a == b:
            continue
        k = len(sets[a] & sets[b])
        name = next(o[2] for o in OV if o[0] <= k <= o[1])
        if len(acc[name]) < 40:
            g = R[a] - R[b]
            acc[name].append((np.abs(g[ia] - g[ib]) / d).mean())
    for name, v in acc.items():
        if v:
            ov[name].append(np.mean(v))
print(f"\n1  same photo, place-free redraw, seed 21 vs seed 22: {np.median(seed):.2f}")
print(f"   distance to the 16th nearest conditioning photo, median over candidates and photos: {np.median(radius):.0f} km")
print("\n2  | distance between the two places | share of pairs | mean shift (nats) | mean shift / distance | share of the mean-pair mPL |")
for name, v in band.items():
    a = np.median(np.array(v), 0)
    print(f"   | {name} | {100 * a[0]:.1f}% | {a[1]:.3f} | {a[2]:.2f} | {100 * a[3]:.0f}% |")
print("\n3  | conditioning photos shared by the two releases | mPL between them | photos |")
for name, v in ov.items():
    print(f"   | {name} | {np.median(v) if v else float('nan'):.2f} | {len(v)} |")
