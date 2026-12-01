# An attacker that learns from released photos (GeoCLIP + learned trust, 92 photos, decoys drawn from the fixed anchors only)

Definitions in learned_attacker.py.  beta: how much the trained attacker trusts what the redrawn regions show (1 = face value, 0 = ignore).  mPL in nats / 1000 km, on held-out photos (5-fold), expectation over the release, median [IQR] over photos.

| eps | beta, all photos [95% CI] | mPL learned, mean over pairs | mPL face value | violation prob. learned | violation prob. face value | log posterior of true place: learned - face value | learned - prior |
|---|---|---|---|---|---|---|---|
| 0.05 | 0.38 [0.32, 0.45] | 1.41 [0.81, 1.97] | 3.60 | 76% | 90% | +0.80 | +0.29 |
| 0.5 | 0.42 [0.35, 0.48] | 1.54 [0.85, 2.13] | 3.65 | 18% | 35% | +0.67 | +0.36 |
| 1 | 0.46 [0.39, 0.52] | 1.67 [0.87, 2.32] | 3.56 | 11% | 21% | +0.55 | +0.43 |
| 2 | 0.51 [0.44, 0.57] | 1.87 [0.94, 2.56] | 3.62 | 7% | 12% | +0.41 | +0.53 |
| 5 | 0.58 [0.51, 0.65] | 2.08 [1.10, 3.08] | 3.57 | 4% | 6% | +0.25 | +0.68 |
| 10 | 0.64 [0.56, 0.71] | 2.27 [1.18, 3.49] | 3.47 | 3% | 4% | +0.17 | +0.82 |
| 20 | 0.67 [0.59, 0.75] | 2.31 [1.16, 3.67] | 3.42 | 2% | 2% | +0.14 | +0.91 |
| 50 | 0.67 [0.59, 0.77] | 2.22 [1.17, 3.79] | 3.31 | 1% | 1% | +0.13 | +0.94 |

- beta rises with eps on 100% of the grid steps; beta at eps 0.05: 0.38, at eps 50: 0.67
- learned mPL (median over photos) rises from 1.41 at eps 0.05 to 2.22 at eps 50; unprotected photo: 4.38
- photos whose learned mPL (mean over pairs) is at most eps: eps 0.05: 1/92, eps 0.5: 14/92, eps 1: 27/92, eps 2: 49/92, eps 5: 89/92, eps 10: 92/92, eps 20: 92/92, eps 50: 92/92
