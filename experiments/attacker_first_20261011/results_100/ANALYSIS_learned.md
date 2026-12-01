# An attacker that learns from released photos (GeoCLIP + learned trust, 92 photos)

Definitions in learned_attacker.py.  beta: how much the trained attacker trusts what the redrawn regions show (1 = face value, 0 = ignore).  mPL in nats / 1000 km, on held-out photos (5-fold), expectation over the release, median [IQR] over photos.

| eps | beta, all photos [95% CI] | mPL learned, mean over pairs | mPL face value | violation prob. learned | violation prob. face value | log posterior of true place: learned - face value | learned - prior |
|---|---|---|---|---|---|---|---|
| 0.05 | 0.45 [0.38, 0.51] | 1.58 [0.92, 2.34] | 3.59 | 78% | 90% | +0.57 | +0.41 |
| 0.5 | 0.53 [0.46, 0.59] | 1.84 [1.03, 2.79] | 3.45 | 22% | 36% | +0.35 | +0.57 |
| 1 | 0.58 [0.51, 0.65] | 2.08 [1.10, 3.11] | 3.48 | 13% | 19% | +0.24 | +0.67 |
| 2 | 0.63 [0.56, 0.70] | 2.26 [1.14, 3.33] | 3.49 | 8% | 12% | +0.17 | +0.76 |
| 5 | 0.68 [0.60, 0.77] | 2.41 [1.20, 3.71] | 3.47 | 5% | 6% | +0.11 | +0.87 |
| 10 | 0.70 [0.61, 0.80] | 2.52 [1.23, 3.78] | 3.52 | 3% | 4% | +0.09 | +0.92 |
| 20 | 0.72 [0.62, 0.82] | 2.58 [1.26, 3.91] | 3.56 | 2% | 2% | +0.08 | +0.95 |
| 50 | 0.73 [0.63, 0.83] | 2.61 [1.29, 4.03] | 3.57 | 1% | 1% | +0.08 | +0.97 |

- beta rises with eps on 100% of the grid steps; beta at eps 0.05: 0.45, at eps 50: 0.73
- learned mPL (median over photos) rises from 1.58 at eps 0.05 to 2.61 at eps 50; unprotected photo: 4.38
- photos whose learned mPL (mean over pairs) is at most eps: eps 0.05: 1/92, eps 0.5: 10/92, eps 1: 22/92, eps 2: 41/92, eps 5: 82/92, eps 10: 92/92, eps 20: 92/92, eps 50: 92/92
