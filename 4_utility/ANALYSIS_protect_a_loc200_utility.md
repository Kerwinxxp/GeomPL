# Mechanism A, utility of the releases against eps: 200 photos, public photos: loc200

Utility = cosine similarity of the release to the original photo (CLIP ViT-H image embedding; 1 = the original itself).  Definitions in protect_a_utility.py.  Per photo: mean over the 4 releases.

Share of the frame that is redrawn (the same at every eps): median 0.42, range 0.00 to 0.99

## whole frame

| eps | similarity to the original: median [quartiles] | minus the reference (eps -> 0): median | photos above the reference |
|---|---|---|---|
| 0.05 | 0.665 [0.484, 0.860] | -0.000 | 94 / 200 |
| 0.25 | 0.662 [0.476, 0.858] | -0.000 | 98 / 200 |
| 0.5 | 0.659 [0.478, 0.852] | +0.000 | 108 / 200 |
| 1 | 0.668 [0.487, 0.857] | +0.001 | 115 / 200 |
| 2 | 0.673 [0.492, 0.860] | +0.002 | 123 / 200 |
| 3.5 | 0.684 [0.507, 0.864] | +0.006 | 121 / 200 |
| 5 | 0.678 [0.517, 0.868] | +0.007 | 129 / 200 |
| 7.5 | 0.685 [0.529, 0.863] | +0.008 | 134 / 200 |
| 10 | 0.689 [0.538, 0.863] | +0.011 | 137 / 200 |
| reference (eps -> 0) | 0.664 [0.485, 0.860] | | |

- photos higher at eps 10 than at eps 0.05: 140 / 200; median difference +0.009
- rank correlation with eps within a photo: median +0.53, quartiles -0.23 to +0.82
- distance left to the original at eps 10: median 1 - similarity = 0.311 (reference: 0.336)

## redrawn regions only

| eps | similarity to the original: median [quartiles] | minus the reference (eps -> 0): median | photos above the reference |
|---|---|---|---|
| 0.05 | 0.639 [0.509, 0.746] | -0.000 | 88 / 200 |
| 0.25 | 0.632 [0.495, 0.755] | -0.001 | 88 / 200 |
| 0.5 | 0.626 [0.505, 0.748] | -0.002 | 77 / 200 |
| 1 | 0.635 [0.515, 0.750] | +0.000 | 101 / 200 |
| 2 | 0.650 [0.516, 0.759] | +0.003 | 106 / 200 |
| 3.5 | 0.646 [0.526, 0.761] | +0.006 | 117 / 200 |
| 5 | 0.646 [0.536, 0.762] | +0.006 | 118 / 200 |
| 7.5 | 0.662 [0.545, 0.759] | +0.009 | 122 / 200 |
| 10 | 0.660 [0.551, 0.759] | +0.011 | 122 / 200 |
| reference (eps -> 0) | 0.637 [0.515, 0.751] | | |

- photos higher at eps 10 than at eps 0.05: 126 / 200; median difference +0.012
- rank correlation with eps within a photo: median +0.43, quartiles -0.33 to +0.80
- distance left to the original at eps 10: median 1 - similarity = 0.340 (reference: 0.363)

