# One attacker trained once on releases, frozen, used at every eps (92 photos, decoys from the fixed anchors)

Definitions in fixed_attacker.py.  Prior = marginal over releases.  mPL in nats / 1000 km, held-out photos (5-fold), expectation over the release, median over photos.

## The frozen model

trust beta(I) = sum of weight x standardised feature; weights fit on all photos [95% bootstrap CI]

| feature of the release | weight |
|---|---|
| constant | +0.634 [+0.560, +0.725] |
| overlap of the two messages | -0.085 [-0.173, -0.009] |
| distance between them | -0.047 [-0.114, +0.040] |
| specificity of the regions' message | +0.164 [+0.100, +0.241] |

## Against eps (the same model at every eps)

| eps | mean trust [95% CI] | mPL, frozen model | mPL, frozen model without features | mPL, face value | violation prob. frozen / without features / face value | log posterior of true place: frozen - without features | frozen - face value | frozen - prior |
|---|---|---|---|---|---|---|---|---|
| 0.05 | 0.62 [0.55, 0.70] | 1.53 [1.11, 1.99] | 1.41 | 2.89 | 80% / 79% / 89% | +0.057 | +0.76 | -0.09 |
| 0.5 | 0.62 [0.55, 0.70] | 1.54 [1.13, 2.05] | 1.39 | 2.83 | 20% / 18% / 32% | +0.047 | +0.65 | +0.00 |
| 1 | 0.63 [0.56, 0.71] | 1.55 [1.13, 2.09] | 1.41 | 2.83 | 12% / 10% / 18% | +0.037 | +0.54 | +0.09 |
| 2 | 0.63 [0.56, 0.71] | 1.66 [1.11, 2.12] | 1.46 | 2.93 | 7% / 6% / 11% | +0.027 | +0.41 | +0.20 |
| 5 | 0.64 [0.56, 0.72] | 1.73 [1.04, 2.21] | 1.48 | 3.02 | 4% / 3% / 5% | +0.016 | +0.26 | +0.35 |
| 10 | 0.64 [0.56, 0.72] | 1.72 [0.99, 2.32] | 1.41 | 2.85 | 2% / 2% / 4% | +0.007 | +0.15 | +0.47 |
| 20 | 0.63 [0.56, 0.72] | 1.71 [1.02, 2.33] | 1.47 | 2.98 | 2% / 1% / 2% | +0.001 | +0.10 | +0.53 |
| 50 | 0.63 [0.56, 0.71] | 1.65 [1.00, 2.33] | 1.48 | 2.99 | 1% / 1% / 1% | -0.003 | +0.08 | +0.55 |

- frozen model, median mPL: 1.53 at eps 0.05, 1.73 at eps 5, 1.71 at eps 20; rises on 49% of the grid steps up to eps 20
- photos whose frozen-model mPL is higher at eps 20 than at eps 0.05: 59 / 92
- unprotected photo: 4.61
- photos whose frozen-model mPL (mean over pairs) is at most eps: eps 0.05: 1/92, eps 0.5: 12/92, eps 1: 20/92, eps 2: 61/92, eps 5: 92/92, eps 10: 92/92, eps 20: 92/92, eps 50: 92/92
