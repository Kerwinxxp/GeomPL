# First round: attacker-measured evidence of the vocabulary groups (GeoCLIP, 222 photos)

Definitions in shapley_groups.py.  Exact Shapley over all coalitions, K = 4 inpaintings each; 95% CIs by bootstrap over photos.

## 1  Measurement quality

| r km | photo total, median (nats) | photos with total > 0 | split-half reliability of the players' evidence |
|---|---|---|---|
| 1 | 0.16 [0.13, 0.25] | 174 | 0.94 [0.91, 0.96] |
| 3 | 0.92 [0.60, 1.12] | 185 | 0.94 [0.92, 0.96] |
| 10 | 2.56 [1.86, 3.08] | 202 | 0.94 [0.93, 0.95] |
| 30 | 3.33 [2.94, 4.03] | 208 | 0.94 [0.93, 0.95] |
| 100 | 4.55 [3.85, 5.42] | 210 | 0.94 [0.93, 0.95] |
| 300 | 6.24 [5.54, 7.20] | 218 | 0.94 [0.93, 0.95] |
| 1000 | 8.35 [7.54, 9.12] | 216 | 0.94 [0.93, 0.95] |
| 3000 | 9.58 [8.48, 10.87] | 213 | 0.93 [0.92, 0.95] |

## 2  Where the evidence is, by group

Share of all photos' evidence held by the group (ratio of sums), against its share of the area.  Sensitive = evidence density above the photo's average at 5 or more of the 8 scales.

| group | photos | sensitive in | share of area | 1 km | 3 km | 10 km | 30 km | 100 km | 300 km | 1000 km | 3000 km |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sky | 128 | 5 | 16% | 6% | 5% | 5% | 5% | 6% | 7% | 7% | 7% |
| vegetation | 136 | 46 | 15% | 6% | 6% | 7% | 8% | 9% | 10% | 12% | 13% |
| terrain and water | 98 | 43 | 16% | 9% | 9% | 11% | 10% | 13% | 16% | 16% | 17% |
| buildings and structures | 147 | 88 | 20% | 36% | 38% | 35% | 35% | 33% | 32% | 31% | 30% |
| ground and roads | 71 | 20 | 4% | 4% | 4% | 4% | 4% | 4% | 3% | 3% | 3% |
| signs and street objects | 83 | 49 | 2% | 5% | 5% | 4% | 5% | 4% | 3% | 3% | 3% |
| vehicles | 30 | 15 | 3% | 1% | 2% | 4% | 4% | 3% | 3% | 3% | 3% |
| people and animals | 83 | 43 | 7% | 10% | 9% | 8% | 7% | 6% | 6% | 6% | 6% |
| indoor and objects | 46 | 15 | 4% | 4% | 4% | 4% | 4% | 4% | 3% | 3% | 2% |
| other | 208 | 135 | 12% | 18% | 18% | 18% | 18% | 17% | 17% | 16% | 15% |

## 3  The sensitive set

Sensitive players per photo (count: photos): 0: 22, 1: 50, 2: 65, 3: 66, 4: 14, 5: 5

Cross-fitted: players selected with the rule on one seed half, their evidence read on the other half.

| r km | share of the photos' evidence in the selected players | their share of the area |
|---|---|---|
| 1 | 64% [59, 69] | 34% [31, 37] |
| 3 | 65% [60, 70] | 34% [31, 37] |
| 10 | 65% [61, 70] | 34% [31, 37] |
| 30 | 63% [59, 67] | 34% [31, 37] |
| 100 | 61% [57, 65] | 34% [31, 37] |
| 300 | 59% [55, 63] | 34% [31, 37] |
| 1000 | 58% [54, 61] | 34% [31, 37] |
| 3000 | 58% [54, 62] | 34% [31, 37] |
