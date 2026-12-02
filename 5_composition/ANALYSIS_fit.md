# A composition law for the leakage: 150 photos (2-5 cues), 5400 observations (photo x eps x draw)

Definitions and hypotheses in fit_composition.py.  Loss: squared error of log L_all.  Held-out = 5-fold cross-validation by photo.  Cue groups: buildings and structures (78), ground and roads (18), indoor and objects (14), other (118), people and animals (39), signs and street objects (47), sky (4), terrain and water (36), vegetation (40), vehicles (15).

## 1  Mechanism's decoys, all eps pooled: held-out fit of each model

| model | form | parameters (fit on all; 95% bootstrap over photos) | held-out R^2 of log L_all | median rel. error |
|---|---|---|---|---|
| M0 | sum_k L_k | - | 0.731 | 0.471 |
| M1 | a * sum_k L_k | a = 0.65 [0.62, 0.67] | 0.902 | 0.229 |
| M2 | b * max_k L_k | b = 1.01 [1.00, 1.02] | 0.958 | 0.086 |
| M3 | c * (sum_k L_k^p)^(1/p) | c = 0.98 [0.97, 1.00], p = 4.85 [4.16, 5.74] | 0.959 | 0.088 |
| M4 | sum_k alpha_t L_k | alpha: see table 2 | 0.902 | 0.229 |
| M5 | (sum_k alpha_t L_k^p)^(1/p) | p = 4.90 [4.19, 5.93]; alpha: see table 2 | 0.958 | 0.093 |
| F1 | field: a * sum_k F_k | a = 0.68 | 0.899 | 0.268 |
| F4 | field: sum_k alpha_t F_k | alpha: see table 2 | 0.848 | 0.253 |

## 2  Group weights alpha_t (fit on all data; 95% bootstrap over photos for the L-level models)

| group | cues | M4 (L level) | M5 (L level, with p) | F4 (field level) |
|---|---|---|---|---|
| buildings and structures | 78 | 0.73 [0.67, 0.78] | 0.92 [0.83, 1.01] | 0.82 |
| ground and roads | 18 | 0.68 [0.43, 0.82] | 1.48 [0.86, 2.65] | 0.58 |
| indoor and objects | 14 | 0.51 [0.16, 0.70] | 0.81 [0.11, 1.66] | 0.30 |
| other | 118 | 0.53 [0.45, 0.61] | 1.03 [0.86, 1.30] | 0.44 |
| people and animals | 39 | 0.66 [0.53, 0.75] | 1.02 [0.80, 1.22] | 0.55 |
| signs and street objects | 47 | 0.56 [0.38, 0.69] | 0.89 [0.56, 1.25] | 0.45 |
| sky * | 4 | 0.37 [0.00, 0.68] | 0.68 [0.17, 1.19] | 0.66 |
| terrain and water | 36 | 0.71 [0.62, 0.79] | 0.87 [0.76, 0.96] | 0.77 |
| vegetation | 40 | 0.66 [0.56, 0.74] | 0.87 [0.76, 0.96] | 0.66 |
| vehicles | 15 | 0.62 [0.24, 0.76] | 0.96 [0.64, 1.19] | 0.62 |

\* fewer than 10 cues: weight not reliable.

## 3  M3 refit per eps: p and c against eps (95% bootstrap over photos)

| eps | p | c | held-out R^2 (M3) | held-out R^2 (M1) | held-out R^2 (M2) |
|---|---|---|---|---|---|
| 0.05 | 7.33 [4.55, 19.50] | 0.97 [0.95, 0.99] | 0.945 | 0.883 | 0.945 |
| 0.25 | 3.91 [3.06, 5.66] | 0.96 [0.94, 0.98] | 0.950 | 0.900 | 0.947 |
| 0.5 | 4.87 [3.65, 9.09] | 0.97 [0.95, 0.98] | 0.951 | 0.886 | 0.950 |
| 1 | 6.42 [4.94, 9.83] | 0.99 [0.97, 1.01] | 0.954 | 0.876 | 0.953 |
| 2 | 4.77 [3.65, 7.12] | 0.99 [0.97, 1.00] | 0.941 | 0.855 | 0.939 |
| 3.5 | 4.55 [3.55, 6.66] | 0.99 [0.97, 1.01] | 0.945 | 0.859 | 0.942 |
| 5 | 4.85 [3.73, 7.44] | 1.00 [0.98, 1.02] | 0.946 | 0.860 | 0.944 |
| 7.5 | 4.20 [3.49, 5.35] | 0.99 [0.97, 1.01] | 0.944 | 0.860 | 0.941 |
| 10 | 5.38 [4.03, 9.16] | 1.01 [0.99, 1.03] | 0.945 | 0.857 | 0.944 |

## 4  Check: the true cues of the original photo (150 photos, one observation each)

| model | parameters | held-out R^2 | median rel. error |
|---|---|---|---|
| M0 | - | 0.427 | 0.676 |
| M1 | a = 0.58 [0.56, 0.61] | 0.905 | 0.181 |
| M2 | b = 1.14 [1.11, 1.17] | 0.963 | 0.109 |
| M3 | c = 1.05 [1.01, 1.09], p = 3.88 [3.05, 5.48] | 0.969 | 0.080 |
| M4 | alpha: buildings and structures 0.55 [0.48, 0.63], ground and roads 0.62 [0.19, 0.87], indoor and objects 0.45 [0.10, 0.68], other 0.61 [0.51, 0.68], people and animals 0.57 [0.47, 0.66], signs and street objects 0.66 [0.51, 0.77], terrain and water 0.63 [0.53, 0.73], vegetation 0.58 [0.47, 0.66], vehicles 0.49 [0.30, 0.63] | 0.888 | 0.172 |
| M5 | - | 0.969 | 0.084 |
| F1 | a = 0.66 | 0.899 | 0.180 |
| F4 | alpha: buildings and structures 0.84, ground and roads 0.11, indoor and objects 0.26, other 0.35, people and animals 0.46, signs and street objects 0.42, terrain and water 0.88, vegetation 0.72, vehicles 0.81 | 0.663 | 0.203 |

## 5  Hypotheses

- H1 (p > 1, M3 beats M1 out of sample): p interval lower end 4.16 -> holds; held-out R^2 M3 0.959 vs M1 0.902 vs M2 0.958.
- H2 (group weights add < 0.02 R^2): M4 - M1 = -0.000, M5 - M3 = -0.001, F4 - F1 = -0.050.
- H3 (true cues, same order of p): decoys p = 4.85 [4.16, 5.74], true cues p = 3.88 [3.05, 5.48].
