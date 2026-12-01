# One attacker trained once on releases, frozen, used at every eps (92 photos)

Definitions in fixed_attacker.py.  Prior = marginal over releases.  mPL in nats / 1000 km, held-out photos (5-fold), expectation over the release, median over photos.

## The frozen model

trust beta(I) = sum of weight x standardised feature; weights fit on all photos [95% bootstrap CI]

| feature of the release | weight |
|---|---|
| constant | +0.742 [+0.635, +0.872] |
| overlap of the two messages | -0.097 [-0.176, -0.015] |
| distance between them | -0.013 [-0.109, +0.092] |
| specificity of the regions' message | +0.191 [+0.114, +0.273] |

## Against eps (the same model at every eps)

| eps | mean trust [95% CI] | mPL, frozen model | mPL, frozen model without features | mPL, face value | violation prob. frozen / without features / face value | log posterior of true place: frozen - without features | frozen - face value | frozen - prior |
|---|---|---|---|---|---|---|---|---|
| 0.05 | 0.74 [0.64, 0.84] | 1.87 [1.31, 2.46] | 1.73 | 2.91 | 84% / 83% / 90% | +0.066 | +0.51 | +0.02 |
| 0.5 | 0.74 [0.65, 0.85] | 1.96 [1.20, 2.49] | 1.74 | 2.92 | 25% / 22% / 33% | +0.042 | +0.34 | +0.23 |
| 1 | 0.74 [0.65, 0.85] | 1.98 [1.13, 2.58] | 1.76 | 2.88 | 14% / 13% / 19% | +0.028 | +0.25 | +0.34 |
| 2 | 0.74 [0.65, 0.86] | 1.96 [1.10, 2.66] | 1.73 | 2.86 | 8% / 7% / 11% | +0.016 | +0.17 | +0.44 |
| 5 | 0.74 [0.65, 0.86] | 1.90 [1.07, 2.69] | 1.69 | 2.83 | 4% / 4% / 5% | +0.006 | +0.11 | +0.53 |
| 10 | 0.74 [0.64, 0.86] | 1.87 [1.07, 2.72] | 1.68 | 2.81 | 3% / 2% / 3% | +0.003 | +0.08 | +0.57 |
| 20 | 0.74 [0.64, 0.86] | 1.88 [1.06, 2.73] | 1.67 | 2.77 | 2% / 2% / 2% | +0.003 | +0.06 | +0.59 |
| 50 | 0.74 [0.64, 0.85] | 1.89 [1.03, 2.74] | 1.65 | 2.74 | 1% / 1% / 1% | +0.004 | +0.05 | +0.62 |

- frozen model, median mPL: 1.87 at eps 0.05, 1.90 at eps 5, 1.88 at eps 20; rises on 41% of the grid steps up to eps 20
- photos whose frozen-model mPL is higher at eps 20 than at eps 0.05: 50 / 92
- unprotected photo: 4.61
- photos whose frozen-model mPL (mean over pairs) is at most eps: eps 0.05: 1/92, eps 0.5: 9/92, eps 1: 19/92, eps 2: 48/92, eps 5: 92/92, eps 10: 92/92, eps 20: 92/92, eps 50: 92/92
