# Mechanism A, content cost of the releases against eps, public photos: loc200

Against the original photo.  Definitions in protect_a_content_cost.py and protect_a_captions.py.  Per photo: mean over the releases; median [quartiles] over photos.  'Closer at eps 10' = photos whose value at eps 10 is closer to the original than at eps 0.05.

## PSNR, whole frame (dB), 200 photos

| eps | 0.05 | 0.25 | 0.5 | 1 | 2 | 3.5 | 5 | 7.5 | 10 | reference (eps -> 0) |
|---|---|---|---|---|---|---|---|---|---|---|
| median | 14.263 | 14.268 | 14.263 | 14.303 | 14.275 | 14.316 | 14.391 | 14.365 | 14.314 | 14.266 |
| quartiles | 12.02 to 17.39 | 12.04 to 17.39 | 12.05 to 17.32 | 11.99 to 17.32 | 12.10 to 17.29 | 12.16 to 17.28 | 12.14 to 17.43 | 12.18 to 17.42 | 12.05 to 17.42 | 12.00 to 17.40 |

- closer to the original at eps 10 than at eps 0.05: 105 / 200; median paired difference +0.012
- rank correlation of 'closeness to the original' with eps within a photo: median +0.11

## PSNR, redrawn regions (dB), 200 photos

| eps | 0.05 | 0.25 | 0.5 | 1 | 2 | 3.5 | 5 | 7.5 | 10 | reference (eps -> 0) |
|---|---|---|---|---|---|---|---|---|---|---|
| median | 10.507 | 10.505 | 10.522 | 10.517 | 10.516 | 10.563 | 10.551 | 10.540 | 10.522 | 10.500 |
| quartiles | 9.15 to 11.96 | 9.13 to 11.95 | 9.16 to 11.96 | 9.07 to 12.01 | 9.07 to 11.92 | 9.16 to 12.01 | 9.20 to 12.03 | 9.18 to 12.06 | 9.14 to 12.03 | 9.16 to 11.96 |

- closer to the original at eps 10 than at eps 0.05: 105 / 200; median paired difference +0.012
- rank correlation of 'closeness to the original' with eps within a photo: median +0.11

## LPIPS, whole frame, 200 photos

| eps | 0.05 | 0.25 | 0.5 | 1 | 2 | 3.5 | 5 | 7.5 | 10 | reference (eps -> 0) |
|---|---|---|---|---|---|---|---|---|---|---|
| median | 0.330 | 0.332 | 0.331 | 0.332 | 0.331 | 0.332 | 0.331 | 0.330 | 0.330 | 0.329 |
| quartiles | 0.20 to 0.50 | 0.20 to 0.49 | 0.20 to 0.49 | 0.21 to 0.49 | 0.21 to 0.49 | 0.20 to 0.49 | 0.20 to 0.49 | 0.21 to 0.48 | 0.21 to 0.48 | 0.20 to 0.50 |

- closer to the original at eps 10 than at eps 0.05: 113 / 200; median paired difference -0.001
- rank correlation of 'closeness to the original' with eps within a photo: median +0.28

## LPIPS, redrawn regions, 200 photos

| eps | 0.05 | 0.25 | 0.5 | 1 | 2 | 3.5 | 5 | 7.5 | 10 | reference (eps -> 0) |
|---|---|---|---|---|---|---|---|---|---|---|
| median | 0.642 | 0.643 | 0.643 | 0.642 | 0.645 | 0.643 | 0.645 | 0.640 | 0.640 | 0.645 |
| quartiles | 0.54 to 0.74 | 0.54 to 0.75 | 0.54 to 0.74 | 0.54 to 0.74 | 0.54 to 0.74 | 0.54 to 0.74 | 0.54 to 0.73 | 0.54 to 0.73 | 0.54 to 0.73 | 0.54 to 0.74 |

- closer to the original at eps 10 than at eps 0.05: 113 / 200; median paired difference -0.003
- rank correlation of 'closeness to the original' with eps within a photo: median +0.31

## Description consistency, BERTScore F1, 200 photos

| eps | 0.05 | 0.25 | 0.5 | 1 | 2 | 3.5 | 5 | 7.5 | 10 | reference (eps -> 0) |
|---|---|---|---|---|---|---|---|---|---|---|
| median | 0.910 | 0.909 | 0.908 | 0.909 | 0.908 | 0.910 | 0.910 | 0.910 | 0.910 | 0.909 |
| quartiles | 0.90 to 0.93 | 0.89 to 0.93 | 0.90 to 0.93 | 0.90 to 0.92 | 0.90 to 0.93 | 0.90 to 0.93 | 0.90 to 0.93 | 0.90 to 0.93 | 0.90 to 0.93 | 0.90 to 0.93 |

- closer to the original at eps 10 than at eps 0.05: 108 / 200; median paired difference +0.001
- rank correlation of 'closeness to the original' with eps within a photo: median +0.15

## Description consistency, ROUGE-L F1, 200 photos

| eps | 0.05 | 0.25 | 0.5 | 1 | 2 | 3.5 | 5 | 7.5 | 10 | reference (eps -> 0) |
|---|---|---|---|---|---|---|---|---|---|---|
| median | 0.362 | 0.355 | 0.357 | 0.352 | 0.352 | 0.363 | 0.363 | 0.366 | 0.361 | 0.351 |
| quartiles | 0.29 to 0.46 | 0.30 to 0.45 | 0.30 to 0.45 | 0.31 to 0.46 | 0.30 to 0.45 | 0.31 to 0.46 | 0.31 to 0.45 | 0.31 to 0.46 | 0.30 to 0.46 | 0.29 to 0.47 |

- closer to the original at eps 10 than at eps 0.05: 105 / 200; median paired difference +0.004
- rank correlation of 'closeness to the original' with eps within a photo: median +0.12

