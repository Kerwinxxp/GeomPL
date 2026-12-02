# Mechanism A, location utility of the releases against eps: 200 photos, public photos: loc200

Utility loss of a release = mean over its cues of the distance between the true place and the cue's decoy place (km).  Per photo: mean over the 4 releases.  Definitions in protect_a_geo_utility.py.

| eps | utility loss (km): median [quartiles] over photos | expected value E[d] of the decoy density (km) |
|---|---|---|
| 0.05 | 9,461 [8,508, 10,254] | 9,534 |
| 0.25 | 7,603 [6,752, 8,321] | 7,725 |
| 0.5 | 5,772 [5,023, 6,417] | 5,872 |
| 1 | 3,540 [3,076, 4,037] | 3,642 |
| 2 | 1,894 [1,637, 2,161] | 1,952 |
| 3.5 | 1,100 [948, 1,255] | 1,134 |
| 5 | 773 [666, 882] | 797 |
| 7.5 | 517 [445, 589] | 532 |
| 10 | 388 [334, 442] | 400 |

- photos whose loss is lower at eps 10 than at eps 0.05: 200 / 200
- rank correlation of the loss with eps within a photo: median -1.00, range -1.00 to -1.00
- content cost, the same at every eps (protect_a_utility.py): similarity of the release to the original 0.69 (whole frame, eps 10) against 0.66 (eps 0.05); the original is 1
