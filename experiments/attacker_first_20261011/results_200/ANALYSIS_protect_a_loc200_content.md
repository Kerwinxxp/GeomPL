# Mechanism A, content cost of the releases against eps, public photos: loc200

Against the original photo.  Definitions in protect_a_content_cost.py and protect_a_captions.py.  Per photo: mean over the releases; median [quartiles] over photos.  'Closer at eps 10' = photos whose value at eps 10 is closer to the original than at eps 0.05.

## PSNR, whole frame (dB), 179 photos

| eps | 0.05 | 0.25 | 0.5 | 1 | 2 | 3.5 | 5 | 7.5 | 10 | reference (eps -> 0) |
|---|---|---|---|---|---|---|---|---|---|---|
| median | 14.249 | 14.238 | 14.237 | 14.376 | 14.359 | 14.334 | 14.442 | 14.370 | 14.301 | 14.253 |
| quartiles | 11.88 to 17.50 | 11.88 to 17.49 | 11.83 to 17.34 | 11.77 to 17.34 | 11.77 to 17.37 | 12.01 to 17.30 | 12.06 to 17.45 | 12.05 to 17.45 | 12.03 to 17.46 | 11.89 to 17.50 |

- closer to the original at eps 10 than at eps 0.05: 96 / 179; median paired difference +0.018
- rank correlation of 'closeness to the original' with eps within a photo: median +0.18

## PSNR, redrawn regions (dB), 179 photos

| eps | 0.05 | 0.25 | 0.5 | 1 | 2 | 3.5 | 5 | 7.5 | 10 | reference (eps -> 0) |
|---|---|---|---|---|---|---|---|---|---|---|
| median | 10.554 | 10.542 | 10.549 | 10.595 | 10.607 | 10.633 | 10.639 | 10.605 | 10.589 | 10.583 |
| quartiles | 9.18 to 12.10 | 9.14 to 12.10 | 9.18 to 12.08 | 9.08 to 12.07 | 9.08 to 12.01 | 9.15 to 12.09 | 9.19 to 12.12 | 9.18 to 12.08 | 9.14 to 12.10 | 9.18 to 12.13 |

- closer to the original at eps 10 than at eps 0.05: 96 / 179; median paired difference +0.018
- rank correlation of 'closeness to the original' with eps within a photo: median +0.18

## LPIPS, whole frame, 179 photos

| eps | 0.05 | 0.25 | 0.5 | 1 | 2 | 3.5 | 5 | 7.5 | 10 | reference (eps -> 0) |
|---|---|---|---|---|---|---|---|---|---|---|
| median | 0.331 | 0.333 | 0.333 | 0.332 | 0.333 | 0.334 | 0.333 | 0.333 | 0.333 | 0.330 |
| quartiles | 0.21 to 0.50 | 0.21 to 0.49 | 0.21 to 0.49 | 0.21 to 0.49 | 0.21 to 0.49 | 0.21 to 0.49 | 0.21 to 0.49 | 0.21 to 0.49 | 0.21 to 0.49 | 0.21 to 0.50 |

- closer to the original at eps 10 than at eps 0.05: 103 / 179; median paired difference -0.001
- rank correlation of 'closeness to the original' with eps within a photo: median +0.28

## LPIPS, redrawn regions, 179 photos

| eps | 0.05 | 0.25 | 0.5 | 1 | 2 | 3.5 | 5 | 7.5 | 10 | reference (eps -> 0) |
|---|---|---|---|---|---|---|---|---|---|---|
| median | 0.650 | 0.652 | 0.652 | 0.651 | 0.648 | 0.646 | 0.648 | 0.646 | 0.645 | 0.647 |
| quartiles | 0.54 to 0.75 | 0.54 to 0.75 | 0.54 to 0.74 | 0.54 to 0.75 | 0.54 to 0.74 | 0.54 to 0.74 | 0.54 to 0.74 | 0.54 to 0.73 | 0.54 to 0.73 | 0.54 to 0.75 |

- closer to the original at eps 10 than at eps 0.05: 105 / 179; median paired difference -0.003
- rank correlation of 'closeness to the original' with eps within a photo: median +0.32

## Description consistency, BERTScore F1, 179 photos

| eps | 0.05 | 0.25 | 0.5 | 1 | 2 | 3.5 | 5 | 7.5 | 10 | reference (eps -> 0) |
|---|---|---|---|---|---|---|---|---|---|---|
| median | 0.910 | 0.909 | 0.908 | 0.909 | 0.908 | 0.910 | 0.909 | 0.910 | 0.910 | 0.909 |
| quartiles | 0.90 to 0.93 | 0.90 to 0.92 | 0.90 to 0.92 | 0.90 to 0.92 | 0.90 to 0.93 | 0.90 to 0.93 | 0.90 to 0.93 | 0.90 to 0.93 | 0.90 to 0.93 | 0.90 to 0.92 |

- closer to the original at eps 10 than at eps 0.05: 99 / 179; median paired difference +0.002
- rank correlation of 'closeness to the original' with eps within a photo: median +0.15

## Description consistency, ROUGE-L F1, 179 photos

| eps | 0.05 | 0.25 | 0.5 | 1 | 2 | 3.5 | 5 | 7.5 | 10 | reference (eps -> 0) |
|---|---|---|---|---|---|---|---|---|---|---|
| median | 0.363 | 0.354 | 0.353 | 0.353 | 0.352 | 0.363 | 0.362 | 0.369 | 0.361 | 0.349 |
| quartiles | 0.29 to 0.46 | 0.30 to 0.45 | 0.30 to 0.45 | 0.31 to 0.45 | 0.30 to 0.45 | 0.31 to 0.45 | 0.31 to 0.44 | 0.31 to 0.46 | 0.31 to 0.46 | 0.29 to 0.46 |

- closer to the original at eps 10 than at eps 0.05: 95 / 179; median paired difference +0.004
- rank correlation of 'closeness to the original' with eps within a photo: median +0.13

