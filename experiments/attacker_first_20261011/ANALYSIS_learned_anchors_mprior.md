# An attacker that learns from released photos (GeoCLIP + learned trust, 92 photos, decoys drawn from the fixed anchors only, prior = marginal over photo-independent decoys)

Definitions in learned_attacker.py.  beta: how much the trained attacker trusts what the redrawn regions show (1 = face value, 0 = ignore).  mPL in nats / 1000 km, on held-out photos (5-fold), expectation over the release, median [IQR] over photos.

| eps | beta, all photos [95% CI] | mPL learned, mean over pairs | mPL face value | violation prob. learned | violation prob. face value | log posterior of true place: learned - face value | learned - prior |
|---|---|---|---|---|---|---|---|
| 0.05 | 0.14 [0.12, 0.16] | 0.40 [0.22, 0.60] | 2.89 | 43% | 89% | +0.87 | +0.03 |
| 0.5 | 0.21 [0.19, 0.23] | 0.59 [0.33, 0.86] | 2.83 | 9% | 32% | +0.71 | +0.07 |
| 1 | 0.27 [0.24, 0.31] | 0.77 [0.43, 1.13] | 2.83 | 7% | 18% | +0.57 | +0.12 |
| 2 | 0.35 [0.31, 0.39] | 1.01 [0.50, 1.41] | 2.93 | 5% | 11% | +0.41 | +0.19 |
| 5 | 0.45 [0.41, 0.51] | 1.36 [0.61, 1.85] | 3.02 | 3% | 5% | +0.24 | +0.34 |
| 10 | 0.54 [0.49, 0.61] | 1.55 [0.70, 2.29] | 2.85 | 2% | 4% | +0.15 | +0.46 |
| 20 | 0.60 [0.52, 0.69] | 1.79 [0.74, 2.48] | 2.98 | 2% | 2% | +0.11 | +0.54 |
| 50 | 0.61 [0.52, 0.72] | 1.82 [0.82, 2.50] | 2.99 | 1% | 1% | +0.10 | +0.57 |

- beta rises with eps on 100% of the grid steps; beta at eps 0.05: 0.14, at eps 50: 0.61
- learned mPL (median over photos) rises from 0.40 at eps 0.05 to 1.82 at eps 50; unprotected photo: 4.61
- photos whose learned mPL (mean over pairs) is at most eps: eps 0.05: 4/92, eps 0.5: 36/92, eps 1: 67/92, eps 2: 87/92, eps 5: 92/92, eps 10: 92/92, eps 20: 92/92, eps 50: 92/92
