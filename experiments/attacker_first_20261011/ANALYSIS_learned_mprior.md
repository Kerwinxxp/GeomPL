# An attacker that learns from released photos (GeoCLIP + learned trust, 92 photos, prior = marginal over photo-independent decoys)

Definitions in learned_attacker.py.  beta: how much the trained attacker trusts what the redrawn regions show (1 = face value, 0 = ignore).  mPL in nats / 1000 km, on held-out photos (5-fold), expectation over the release, median [IQR] over photos.

| eps | beta, all photos [95% CI] | mPL learned, mean over pairs | mPL face value | violation prob. learned | violation prob. face value | log posterior of true place: learned - face value | learned - prior |
|---|---|---|---|---|---|---|---|
| 0.05 | 0.26 [0.24, 0.28] | 0.75 [0.43, 1.07] | 2.91 | 64% | 90% | +0.61 | +0.11 |
| 0.5 | 0.38 [0.35, 0.42] | 1.10 [0.60, 1.58] | 2.92 | 15% | 33% | +0.36 | +0.25 |
| 1 | 0.46 [0.42, 0.50] | 1.34 [0.68, 1.88] | 2.88 | 10% | 19% | +0.24 | +0.34 |
| 2 | 0.52 [0.47, 0.58] | 1.51 [0.75, 2.18] | 2.86 | 6% | 11% | +0.16 | +0.43 |
| 5 | 0.60 [0.54, 0.68] | 1.69 [0.86, 2.52] | 2.83 | 4% | 5% | +0.10 | +0.52 |
| 10 | 0.64 [0.57, 0.73] | 1.79 [0.92, 2.71] | 2.81 | 2% | 3% | +0.08 | +0.57 |
| 20 | 0.66 [0.58, 0.76] | 1.84 [0.93, 2.85] | 2.77 | 2% | 2% | +0.06 | +0.59 |
| 50 | 0.68 [0.59, 0.79] | 1.86 [0.95, 3.02] | 2.74 | 1% | 1% | +0.06 | +0.62 |

- beta rises with eps on 100% of the grid steps; beta at eps 0.05: 0.26, at eps 50: 0.68
- learned mPL (median over photos) rises from 0.75 at eps 0.05 to 1.86 at eps 50; unprotected photo: 4.61
- photos whose learned mPL (mean over pairs) is at most eps: eps 0.05: 3/92, eps 0.5: 22/92, eps 1: 30/92, eps 2: 64/92, eps 5: 90/92, eps 10: 92/92, eps 20: 92/92, eps 50: 92/92
