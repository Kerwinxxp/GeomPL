# First round: attacker-measured evidence of the vocabulary groups (GeoCLIP, 100 photos)

Definitions in shapley_groups.py.  Exact Shapley over all coalitions, K = 4 inpaintings each; 95% CIs by bootstrap over photos.

## 1  Measurement quality

| r km | photo total, median (nats) | photos with total > 0 | split-half reliability of the players' evidence |
|---|---|---|---|
| 1 | 0.17 [0.13, 0.30] | 78 | 0.91 [0.87, 0.94] |
| 3 | 0.96 [0.59, 1.22] | 84 | 0.92 [0.90, 0.95] |
| 10 | 2.91 [1.91, 3.75] | 93 | 0.93 [0.91, 0.95] |
| 30 | 4.07 [3.23, 5.05] | 96 | 0.94 [0.92, 0.95] |
| 100 | 5.06 [3.74, 6.32] | 96 | 0.94 [0.92, 0.95] |
| 300 | 7.00 [5.44, 7.77] | 99 | 0.94 [0.92, 0.95] |
| 1000 | 8.15 [7.25, 9.71] | 99 | 0.94 [0.92, 0.95] |
| 3000 | 10.09 [8.43, 11.26] | 97 | 0.94 [0.92, 0.95] |

## 2  Where the evidence is, by group

Share of all photos' evidence held by the group (ratio of sums), against its share of the area.  Sensitive = evidence density above the photo's average at 5 or more of the 8 scales.

| group | photos | sensitive in | share of area | 1 km | 3 km | 10 km | 30 km | 100 km | 300 km | 1000 km | 3000 km |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sky | 63 | 1 | 17% | 7% | 4% | 5% | 6% | 6% | 8% | 7% | 7% |
| vegetation | 67 | 28 | 14% | 9% | 8% | 8% | 9% | 10% | 11% | 13% | 14% |
| terrain and water | 44 | 23 | 14% | 11% | 11% | 13% | 11% | 13% | 16% | 16% | 17% |
| buildings and structures | 73 | 41 | 20% | 29% | 32% | 32% | 33% | 32% | 31% | 29% | 28% |
| ground and roads | 39 | 7 | 5% | 3% | 3% | 3% | 4% | 4% | 3% | 3% | 3% |
| signs and street objects | 38 | 20 | 2% | 7% | 5% | 4% | 5% | 4% | 4% | 4% | 4% |
| vehicles | 18 | 10 | 4% | 2% | 3% | 5% | 4% | 4% | 3% | 3% | 3% |
| people and animals | 42 | 20 | 9% | 10% | 10% | 8% | 8% | 7% | 6% | 6% | 7% |
| indoor and objects | 24 | 8 | 5% | 6% | 6% | 5% | 5% | 5% | 3% | 3% | 3% |
| other | 95 | 65 | 11% | 17% | 18% | 17% | 17% | 16% | 16% | 15% | 15% |

## 3  The sensitive set

Sensitive players per photo (count: photos): 0: 8, 1: 15, 2: 33, 3: 36, 4: 6, 5: 2

Cross-fitted: players selected with the rule on one seed half, their evidence read on the other half.

| r km | share of the photos' evidence in the selected players | their share of the area |
|---|---|---|
| 1 | 58% [53, 65] | 35% [32, 39] |
| 3 | 59% [54, 65] | 35% [32, 39] |
| 10 | 62% [56, 67] | 35% [32, 39] |
| 30 | 61% [55, 66] | 35% [32, 39] |
| 100 | 59% [54, 64] | 35% [32, 39] |
| 300 | 58% [52, 63] | 35% [32, 39] |
| 1000 | 56% [51, 61] | 35% [32, 39] |
| 3000 | 57% [52, 62] | 35% [32, 39] |
