# Mechanism A, location utility of the releases against eps: 92 photos, public photos: loc200

Utility loss of a release = mean over its cues of the distance between the true place and the cue's decoy place (km).  Per photo: mean over the 4 releases.  Definitions in protect_a_geo_utility.py.

| eps | utility loss (km): median [quartiles] over photos | expected value E[d] of the decoy density (km) |
|---|---|---|
| 0.05 | 9,647 [8,508, 10,406] | 9,534 |
| 0.25 | 7,856 [6,733, 8,609] | 7,725 |
| 0.5 | 5,987 [4,972, 6,754] | 5,872 |
| 1 | 3,670 [3,054, 4,239] | 3,642 |
| 2 | 1,962 [1,628, 2,287] | 1,952 |
| 3.5 | 1,139 [943, 1,330] | 1,134 |
| 5 | 800 [662, 935] | 797 |
| 7.5 | 535 [442, 625] | 532 |
| 10 | 401 [332, 469] | 400 |

- photos whose loss is lower at eps 10 than at eps 0.05: 92 / 92
- rank correlation of the loss with eps within a photo: median -1.00, range -1.00 to -1.00
- content cost, the same at every eps (protect_a_utility.py): similarity of the release to the original 0.68 (whole frame, eps 10) against 0.65 (eps 0.05); the original is 1
