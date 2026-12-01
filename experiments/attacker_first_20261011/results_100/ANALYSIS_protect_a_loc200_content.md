# Mechanism A, content cost of the releases against eps, public photos: loc200

Against the original photo.  Definitions in protect_a_content_cost.py and protect_a_captions.py.  Per photo: mean over the releases; median [quartiles] over photos.  'Closer at eps 10' = photos whose value at eps 10 is closer to the original than at eps 0.05.

## PSNR, whole frame (dB), 92 photos

| eps | 0.05 | 0.25 | 0.5 | 1 | 2 | 3.5 | 5 | 7.5 | 10 | reference (eps -> 0) |
|---|---|---|---|---|---|---|---|---|---|---|
| median | 14.121 | 14.137 | 14.143 | 14.056 | 14.090 | 14.104 | 14.047 | 14.067 | 14.076 | 14.109 |
| quartiles | 11.46 to 17.05 | 11.45 to 16.93 | 11.48 to 16.87 | 11.54 to 16.89 | 11.57 to 16.92 | 11.67 to 17.05 | 11.63 to 17.07 | 11.71 to 17.33 | 11.67 to 17.29 | 11.46 to 17.06 |

- closer to the original at eps 10 than at eps 0.05: 50 / 92; median paired difference +0.012
- rank correlation of 'closeness to the original' with eps within a photo: median +0.22

## PSNR, redrawn regions (dB), 92 photos

| eps | 0.05 | 0.25 | 0.5 | 1 | 2 | 3.5 | 5 | 7.5 | 10 | reference (eps -> 0) |
|---|---|---|---|---|---|---|---|---|---|---|
| median | 10.440 | 10.476 | 10.473 | 10.502 | 10.441 | 10.464 | 10.498 | 10.421 | 10.353 | 10.432 |
| quartiles | 9.11 to 12.25 | 9.11 to 12.24 | 9.16 to 12.17 | 9.07 to 12.10 | 9.07 to 12.08 | 9.11 to 12.16 | 9.21 to 12.17 | 9.19 to 12.12 | 9.12 to 12.14 | 9.11 to 12.26 |

- closer to the original at eps 10 than at eps 0.05: 50 / 92; median paired difference +0.012
- rank correlation of 'closeness to the original' with eps within a photo: median +0.22

## LPIPS, whole frame, 92 photos

| eps | 0.05 | 0.25 | 0.5 | 1 | 2 | 3.5 | 5 | 7.5 | 10 | reference (eps -> 0) |
|---|---|---|---|---|---|---|---|---|---|---|
| median | 0.354 | 0.354 | 0.352 | 0.352 | 0.352 | 0.351 | 0.351 | 0.349 | 0.350 | 0.353 |
| quartiles | 0.24 to 0.52 | 0.24 to 0.51 | 0.24 to 0.52 | 0.24 to 0.51 | 0.24 to 0.51 | 0.24 to 0.51 | 0.23 to 0.51 | 0.23 to 0.50 | 0.23 to 0.50 | 0.24 to 0.52 |

- closer to the original at eps 10 than at eps 0.05: 50 / 92; median paired difference -0.000
- rank correlation of 'closeness to the original' with eps within a photo: median +0.21

## LPIPS, redrawn regions, 92 photos

| eps | 0.05 | 0.25 | 0.5 | 1 | 2 | 3.5 | 5 | 7.5 | 10 | reference (eps -> 0) |
|---|---|---|---|---|---|---|---|---|---|---|
| median | 0.653 | 0.656 | 0.654 | 0.651 | 0.650 | 0.650 | 0.654 | 0.654 | 0.653 | 0.651 |
| quartiles | 0.56 to 0.76 | 0.56 to 0.75 | 0.56 to 0.74 | 0.55 to 0.75 | 0.55 to 0.74 | 0.55 to 0.74 | 0.55 to 0.74 | 0.56 to 0.73 | 0.55 to 0.73 | 0.56 to 0.76 |

- closer to the original at eps 10 than at eps 0.05: 51 / 92; median paired difference -0.001
- rank correlation of 'closeness to the original' with eps within a photo: median +0.17

## Description consistency, BERTScore F1, 92 photos

| eps | 0.05 | 0.25 | 0.5 | 1 | 2 | 3.5 | 5 | 7.5 | 10 | reference (eps -> 0) |
|---|---|---|---|---|---|---|---|---|---|---|
| median | 0.911 | 0.910 | 0.909 | 0.912 | 0.910 | 0.911 | 0.909 | 0.910 | 0.910 | 0.912 |
| quartiles | 0.90 to 0.93 | 0.89 to 0.93 | 0.90 to 0.92 | 0.90 to 0.93 | 0.90 to 0.93 | 0.90 to 0.93 | 0.90 to 0.93 | 0.90 to 0.93 | 0.90 to 0.93 | 0.89 to 0.93 |

- closer to the original at eps 10 than at eps 0.05: 56 / 92; median paired difference +0.002
- rank correlation of 'closeness to the original' with eps within a photo: median +0.25

## Description consistency, ROUGE-L F1, 92 photos

| eps | 0.05 | 0.25 | 0.5 | 1 | 2 | 3.5 | 5 | 7.5 | 10 | reference (eps -> 0) |
|---|---|---|---|---|---|---|---|---|---|---|
| median | 0.367 | 0.350 | 0.349 | 0.353 | 0.353 | 0.365 | 0.363 | 0.358 | 0.356 | 0.348 |
| quartiles | 0.30 to 0.48 | 0.30 to 0.45 | 0.30 to 0.46 | 0.31 to 0.47 | 0.32 to 0.48 | 0.31 to 0.46 | 0.31 to 0.45 | 0.30 to 0.45 | 0.30 to 0.45 | 0.29 to 0.47 |

- closer to the original at eps 10 than at eps 0.05: 48 / 92; median paired difference +0.004
- rank correlation of 'closeness to the original' with eps within a photo: median +0.08

