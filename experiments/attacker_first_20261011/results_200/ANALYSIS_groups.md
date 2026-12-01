# First round: attacker-measured evidence of the vocabulary groups (GeoCLIP, 200 photos)

Definitions in shapley_groups.py.  Exact Shapley over all coalitions, K = 4 inpaintings each; 95% CIs by bootstrap over photos.

## 1  Measurement quality

| r km | photo total, median (nats) | photos with total > 0 | split-half reliability of the players' evidence |
|---|---|---|---|
| 1 | 0.17 [0.13, 0.26] | 159 | 0.94 [0.91, 0.96] |
| 3 | 0.87 [0.59, 1.12] | 167 | 0.94 [0.92, 0.96] |
| 10 | 2.56 [1.84, 3.12] | 182 | 0.94 [0.93, 0.95] |
| 30 | 3.39 [2.95, 4.09] | 187 | 0.94 [0.93, 0.95] |
| 100 | 4.55 [3.82, 5.43] | 188 | 0.94 [0.93, 0.95] |
| 300 | 6.17 [5.52, 7.20] | 196 | 0.94 [0.93, 0.95] |
| 1000 | 8.29 [7.41, 9.00] | 194 | 0.94 [0.93, 0.95] |
| 3000 | 9.86 [8.56, 10.88] | 191 | 0.93 [0.92, 0.95] |

## 2  Where the evidence is, by group

Share of all photos' evidence held by the group (ratio of sums), against its share of the area.  Sensitive = evidence density above the photo's average at 5 or more of the 8 scales.

| group | photos | sensitive in | share of area | 1 km | 3 km | 10 km | 30 km | 100 km | 300 km | 1000 km | 3000 km |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sky | 117 | 5 | 17% | 6% | 5% | 5% | 6% | 7% | 8% | 7% | 7% |
| vegetation | 121 | 41 | 14% | 7% | 6% | 7% | 8% | 9% | 10% | 12% | 13% |
| terrain and water | 89 | 39 | 16% | 7% | 8% | 10% | 10% | 13% | 16% | 17% | 17% |
| buildings and structures | 133 | 79 | 21% | 38% | 39% | 36% | 36% | 34% | 33% | 32% | 31% |
| ground and roads | 66 | 18 | 5% | 4% | 4% | 4% | 4% | 4% | 3% | 4% | 4% |
| signs and street objects | 74 | 42 | 2% | 6% | 5% | 4% | 5% | 4% | 3% | 3% | 3% |
| vehicles | 27 | 14 | 3% | 1% | 2% | 4% | 4% | 3% | 3% | 2% | 2% |
| people and animals | 72 | 34 | 7% | 10% | 9% | 7% | 7% | 6% | 5% | 5% | 6% |
| indoor and objects | 39 | 13 | 4% | 4% | 5% | 4% | 4% | 4% | 3% | 2% | 2% |
| other | 188 | 121 | 12% | 17% | 18% | 18% | 18% | 17% | 16% | 16% | 15% |

## 3  The sensitive set

Sensitive players per photo (count: photos): 0: 21, 1: 46, 2: 59, 3: 58, 4: 12, 5: 4

Cross-fitted: players selected with the rule on one seed half, their evidence read on the other half.

| r km | share of the photos' evidence in the selected players | their share of the area |
|---|---|---|
| 1 | 63% [57, 68] | 34% [31, 37] |
| 3 | 64% [59, 69] | 34% [31, 37] |
| 10 | 65% [60, 70] | 34% [31, 37] |
| 30 | 63% [59, 67] | 34% [31, 37] |
| 100 | 60% [56, 64] | 34% [31, 37] |
| 300 | 58% [54, 62] | 34% [31, 37] |
| 1000 | 58% [54, 61] | 34% [31, 37] |
| 3000 | 58% [54, 62] | 34% [31, 37] |
