# Mechanism A, location utility of the releases against eps: 179 photos, public photos: loc200

Utility loss of a release = mean over its cues of the distance between the true place and the cue's decoy place (km).  Per photo: mean over the 4 releases.  Definitions in protect_a_geo_utility.py.

| eps | utility loss (km): median [quartiles] over photos | expected value E[d] of the decoy density (km) |
|---|---|---|
| 0.05 | 9,459 [8,507, 10,255] | 9,534 |
| 0.25 | 7,594 [6,692, 8,323] | 7,725 |
| 0.5 | 5,735 [5,007, 6,424] | 5,872 |
| 1 | 3,522 [3,074, 4,040] | 3,642 |
| 2 | 1,884 [1,632, 2,169] | 1,952 |
| 3.5 | 1,094 [946, 1,260] | 1,134 |
| 5 | 769 [665, 886] | 797 |
| 7.5 | 514 [444, 592] | 532 |
| 10 | 386 [333, 444] | 400 |

- photos whose loss is lower at eps 10 than at eps 0.05: 179 / 179
- rank correlation of the loss with eps within a photo: median -1.00, range -1.00 to -1.00
- content cost, the same at every eps (protect_a_utility.py): similarity of the release to the original 0.69 (whole frame, eps 10) against 0.66 (eps 0.05); the original is 1
