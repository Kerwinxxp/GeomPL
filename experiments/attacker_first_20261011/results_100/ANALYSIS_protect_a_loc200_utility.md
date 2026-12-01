# Mechanism A, utility of the releases against eps: 92 photos, public photos: loc200

Utility = cosine similarity of the release to the original photo (CLIP ViT-H image embedding; 1 = the original itself).  Definitions in protect_a_utility.py.  Per photo: mean over the 4 releases.

Share of the frame that is redrawn (the same at every eps): median 0.45, range 0.02 to 0.97

## whole frame

| eps | similarity to the original: median [quartiles] | minus the reference (eps -> 0): median | photos above the reference |
|---|---|---|---|
| 0.05 | 0.649 [0.483, 0.832] | -0.000 | 44 / 92 |
| 0.25 | 0.639 [0.476, 0.824] | -0.001 | 39 / 92 |
| 0.5 | 0.640 [0.472, 0.833] | -0.000 | 44 / 92 |
| 1 | 0.646 [0.485, 0.827] | +0.001 | 51 / 92 |
| 2 | 0.673 [0.492, 0.824] | +0.002 | 58 / 92 |
| 3.5 | 0.663 [0.505, 0.818] | +0.003 | 56 / 92 |
| 5 | 0.667 [0.512, 0.826] | +0.005 | 60 / 92 |
| 7.5 | 0.672 [0.524, 0.825] | +0.006 | 60 / 92 |
| 10 | 0.681 [0.519, 0.825] | +0.006 | 61 / 92 |
| reference (eps -> 0) | 0.650 [0.479, 0.832] | | |

- photos higher at eps 10 than at eps 0.05: 62 / 92; median difference +0.006
- rank correlation with eps within a photo: median +0.44, quartiles -0.27 to +0.79
- distance left to the original at eps 10: median 1 - similarity = 0.319 (reference: 0.350)

## redrawn regions only

| eps | similarity to the original: median [quartiles] | minus the reference (eps -> 0): median | photos above the reference |
|---|---|---|---|
| 0.05 | 0.620 [0.501, 0.750] | -0.000 | 39 / 92 |
| 0.25 | 0.613 [0.492, 0.755] | -0.002 | 35 / 92 |
| 0.5 | 0.606 [0.501, 0.748] | -0.002 | 32 / 92 |
| 1 | 0.616 [0.520, 0.750] | +0.000 | 47 / 92 |
| 2 | 0.635 [0.516, 0.749] | +0.000 | 47 / 92 |
| 3.5 | 0.631 [0.549, 0.752] | +0.004 | 50 / 92 |
| 5 | 0.626 [0.545, 0.751] | +0.003 | 52 / 92 |
| 7.5 | 0.627 [0.553, 0.753] | +0.006 | 51 / 92 |
| 10 | 0.637 [0.544, 0.757] | +0.008 | 55 / 92 |
| reference (eps -> 0) | 0.622 [0.503, 0.760] | | |

- photos higher at eps 10 than at eps 0.05: 55 / 92; median difference +0.010
- rank correlation with eps within a photo: median +0.41, quartiles -0.43 to +0.74
- distance left to the original at eps 10: median 1 - similarity = 0.363 (reference: 0.378)

