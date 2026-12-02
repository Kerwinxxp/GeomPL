# mPL of the reference releases, read by the frozen attacker: 200 photos (prior = R of the loc200 run)

Original scored again: max abs score difference to the stored one 0.0e+00.  Definitions in gray_mpl.py.

| image | mPL, mean pair (nats / 1000 km): median [quartiles] | max pair: median |
|---|---|---|
| gray-out (regions removed) | 3.47 [2.24, 4.83] | 707 |
| mechanism A, eps 0.05 | 0.49 [0.21, 1.03] | 108 |
| mechanism A, eps 1 | 1.91 [1.00, 3.04] | 428 |
| mechanism A, eps 10 | 2.75 [1.53, 4.05] | 637 |
| JPEG 90 | 4.66 [2.75, 6.84] | 960 |
| original (unprotected) | 4.54 [2.68, 6.76] | 961 |
| original, scored again | 4.54 [2.68, 6.76] | |

Paired, gray-out minus the release (mean over photos [95% bootstrap]); photos where gray-out leaks more:

| eps | difference | gray-out higher |
|---|---|---|
| 0.05 | +3.02 [+2.79, +3.26] | 200 / 200 |
| 0.25 | +2.38 [+2.17, +2.59] | 198 / 200 |
| 0.5 | +2.01 [+1.82, +2.21] | 192 / 200 |
| 1 | +1.64 [+1.47, +1.81] | 186 / 200 |
| 2 | +1.34 [+1.15, +1.53] | 177 / 200 |
| 3.5 | +1.10 [+0.94, +1.26] | 169 / 200 |
| 5 | +0.97 [+0.80, +1.15] | 161 / 200 |
| 7.5 | +0.87 [+0.69, +1.04] | 157 / 200 |
| 10 | +0.78 [+0.60, +0.96] | 158 / 200 |

By scale, median signed evidence E_r = F(true) - mean F(ring r) (nats): what the image says FOR the true place at each scale (mPL above is unsigned: how much the belief moves from R in any direction)

| image | 1 km | 3 km | 10 km | 30 km | 100 km | 300 km | 1000 km | 3000 km |
|---|---|---|---|---|---|---|---|---|
| gray-out | -0.00 | +0.01 | +0.08 | +0.01 | -0.01 | +0.02 | +0.27 | +0.30 |
| mechanism A, eps 0.05 | +0.00 | +0.00 | +0.00 | +0.00 | -0.00 | -0.01 | -0.02 | -0.02 |
| mechanism A, eps 1 | -0.00 | +0.00 | -0.01 | +0.01 | -0.01 | +0.01 | +0.02 | +0.04 |
| mechanism A, eps 10 | +0.00 | +0.00 | -0.03 | -0.03 | -0.03 | +0.04 | +0.19 | +0.58 |
| JPEG 90 | +0.06 | +0.28 | +0.91 | +1.27 | +1.60 | +2.31 | +3.52 | +4.68 |
| original | +0.04 | +0.27 | +0.88 | +1.24 | +1.52 | +2.27 | +3.54 | +4.54 |

Expectation before the run: gray-out between the release at eps 0.05 and the original; JPEG 90 = original.
