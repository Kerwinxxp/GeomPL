# Mechanism A, utility of the releases against eps: 179 photos, public photos: loc200

Utility = cosine similarity of the release to the original photo (CLIP ViT-H image embedding; 1 = the original itself).  Definitions in protect_a_utility.py.  Per photo: mean over the 4 releases.

Share of the frame that is redrawn (the same at every eps): median 0.43, range 0.00 to 0.97

## whole frame

| eps | similarity to the original: median [quartiles] | minus the reference (eps -> 0): median | photos above the reference |
|---|---|---|---|
| 0.05 | 0.663 [0.480, 0.847] | -0.000 | 82 / 179 |
| 0.25 | 0.647 [0.468, 0.840] | -0.000 | 86 / 179 |
| 0.5 | 0.644 [0.474, 0.844] | +0.000 | 93 / 179 |
| 1 | 0.664 [0.485, 0.852] | +0.001 | 102 / 179 |
| 2 | 0.671 [0.491, 0.856] | +0.002 | 112 / 179 |
| 3.5 | 0.683 [0.506, 0.859] | +0.007 | 109 / 179 |
| 5 | 0.677 [0.516, 0.861] | +0.007 | 116 / 179 |
| 7.5 | 0.684 [0.532, 0.857] | +0.009 | 122 / 179 |
| 10 | 0.688 [0.543, 0.861] | +0.012 | 126 / 179 |
| reference (eps -> 0) | 0.659 [0.478, 0.847] | | |

- photos higher at eps 10 than at eps 0.05: 129 / 179; median difference +0.012
- rank correlation with eps within a photo: median +0.55, quartiles -0.12 to +0.82
- distance left to the original at eps 10: median 1 - similarity = 0.312 (reference: 0.341)

## redrawn regions only

| eps | similarity to the original: median [quartiles] | minus the reference (eps -> 0): median | photos above the reference |
|---|---|---|---|
| 0.05 | 0.629 [0.505, 0.742] | -0.000 | 79 / 179 |
| 0.25 | 0.630 [0.494, 0.752] | -0.001 | 76 / 179 |
| 0.5 | 0.623 [0.504, 0.743] | -0.002 | 65 / 179 |
| 1 | 0.630 [0.508, 0.736] | -0.001 | 86 / 179 |
| 2 | 0.641 [0.514, 0.745] | +0.001 | 94 / 179 |
| 3.5 | 0.645 [0.522, 0.751] | +0.006 | 102 / 179 |
| 5 | 0.642 [0.535, 0.749] | +0.006 | 105 / 179 |
| 7.5 | 0.657 [0.545, 0.751] | +0.009 | 109 / 179 |
| 10 | 0.658 [0.552, 0.747] | +0.011 | 111 / 179 |
| reference (eps -> 0) | 0.630 [0.513, 0.743] | | |

- photos higher at eps 10 than at eps 0.05: 115 / 179; median difference +0.013
- rank correlation with eps within a photo: median +0.43, quartiles -0.30 to +0.79
- distance left to the original at eps 10: median 1 - similarity = 0.342 (reference: 0.370)

