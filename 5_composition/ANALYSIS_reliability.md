# Regression dilution check, true cues: 150 photos with 2-5 cues

Definitions in reliability.py.  r_AB = split-half reliability of the summed single-cue field S; b = naive OLS slope (all 4 seeds); b / r_S = classical correction; b_IV = instrumental-variable slope (noise-free S).  Median [quartiles]; mean b_IV [95% bootstrap].

| group | r_AB of S | b (naive) | b / r_S | b_IV | mean b_IV [95%] | photos b_IV < 1 |
|---|---|---|---|---|---|---|
| 2 cues (65) | 0.82 [0.70, 0.89] | 0.73 [0.66, 0.83] | 0.84 [0.74, 0.99] | 0.80 [0.69, 0.92] | 0.81 [0.77, 0.85] | 60 / 65 |
| 3 cues (66) | 0.74 [0.59, 0.80] | 0.58 [0.51, 0.68] | 0.74 [0.61, 0.90] | 0.67 [0.57, 0.81] | 0.49 [0.00, 0.76] | 59 / 66 |
| 4 cues (14) | 0.61 [0.50, 0.79] | 0.43 [0.36, 0.55] | 0.65 [0.42, 0.76] | 0.52 [0.40, 0.71] | 0.55 [0.42, 0.67] | 14 / 14 |
| 5 cues (5) | 0.58 [0.15, 0.67] | 0.39 [0.38, 0.42] | 0.49 [0.40, 0.52] | 0.42 [0.35, 0.47] | -1.65 [-6.17, 0.77] | 4 / 5 |
| 3-5 cues pooled (85) | 0.71 [0.55, 0.79] | 0.57 [0.47, 0.65] | 0.71 [0.57, 0.87] | 0.64 [0.53, 0.80] | 0.37 [-0.09, 0.70] | 77 / 85 |
| all (150) | 0.76 [0.60, 0.84] | 0.65 [0.54, 0.76] | 0.79 [0.65, 0.94] | 0.72 [0.59, 0.87] | 0.56 [0.28, 0.75] | 137 / 150 |

- b_IV against n: Spearman -0.42 [-0.57, -0.26] (naive b: -0.61)
- b_IV - b, median over photos: +0.05; photos where b_IV > b: 141 / 150

Decision rule (before the run): b_IV close to b -> dilution negligible, sub-additivity stands; b_IV close to 1 -> it was noise; in between -> b_IV is the estimate.
