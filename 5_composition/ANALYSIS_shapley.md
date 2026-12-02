# The Shapley reading of the true cues' composition: 150 photos with 2-5 cues

Definitions in shapley_composition.py.  Median [quartiles] over photos; per photo the cue readings are averaged over its cues.  Other players kept.

## 1  What a cue is worth: alone, Shapley share, last in (pair measure L, nats / 1000 km)

| n | photos | alone L(E_k) | Shapley L(phi_k) | last in L(E_all - E_-k) | Shapley / alone | last in / alone | all together L(E_all) |
|---|---|---|---|---|---|---|---|
| 2 | 65 | 3.03 [1.68, 4.47] | 2.18 [1.28, 3.28] | 1.89 [1.20, 2.53] | 0.75 [0.71, 0.83] | 0.62 [0.51, 0.79] | 3.73 [2.16, 5.89] |
| 3 | 66 | 2.61 [1.72, 4.45] | 1.70 [1.10, 2.98] | 1.23 [0.87, 2.12] | 0.61 [0.53, 0.72] | 0.47 [0.37, 0.68] | 4.40 [2.53, 7.60] |
| 4 | 14 | 2.50 [1.50, 5.20] | 1.30 [1.02, 2.66] | 1.31 [0.93, 1.89] | 0.60 [0.54, 0.71] | 0.58 [0.42, 0.80] | 3.50 [2.51, 7.58] |
| 5 | 5 | 1.85 [1.74, 2.22] | 0.98 [0.96, 1.36] | 0.86 [0.69, 1.13] | 0.52 [0.50, 0.62] | 0.37 [0.36, 0.54] | 3.51 [3.47, 4.79] |

## 2  The slope of E_all on the sum of the single cues, split by interaction order

slope = 1 + pairwise part + higher-order part (Harsanyi dividends projected on S)

| n | slope | pairwise part (I_2) | higher-order part (I_3+) | L(S) | L(I_2) | L(I_3+) | L(E_all) |
|---|---|---|---|---|---|---|---|
| 2 | 0.74 [0.66, 0.84] | -0.27 [-0.34, -0.17] | 0.00 [0.00, 0.00] | 5.44 | 1.78 | 0.00 | 3.73 |
| 3 | 0.58 [0.51, 0.68] | -0.54 [-0.67, -0.35] | 0.10 [0.05, 0.19] | 6.80 | 4.76 | 1.78 | 4.40 |
| 4 | 0.43 [0.37, 0.55] | -0.96 [-1.13, -0.65] | 0.40 [0.22, 0.46] | 6.37 | 8.49 | 4.29 | 3.50 |
| 5 | 0.39 [0.38, 0.42] | -1.10 [-1.20, -0.80] | 0.51 [0.38, 0.51] | 7.16 | 7.96 | 3.73 | 3.51 |

Reading: Shapley values add to the joint by construction; the composition question lives in the dividends. A negative pairwise part is the dilution of analyze_original.py; a positive higher-order part would mean the pairwise reading over-states the dilution for 3+ cues (the triple term gives some back).
