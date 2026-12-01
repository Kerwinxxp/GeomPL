# First round: attacker-measured evidence of the vocabulary groups (GeoCLIP, 48 photos)

Definitions in shapley_groups.py.  Exact Shapley over all coalitions, K = 4 inpaintings each; 95% CIs by bootstrap over photos.

## 1  Measurement quality

| r km | photo total, median (nats) | photos with total > 0 | split-half reliability of the players' evidence |
|---|---|---|---|
| 1 | 0.25 [0.15, 0.45] | 42 | 0.91 [0.87, 0.94] |
| 3 | 1.34 [0.61, 2.27] | 42 | 0.92 [0.89, 0.95] |
| 10 | 3.13 [1.98, 4.56] | 46 | 0.93 [0.89, 0.95] |
| 30 | 4.64 [3.35, 7.07] | 47 | 0.94 [0.92, 0.96] |
| 100 | 5.94 [3.99, 8.22] | 46 | 0.95 [0.93, 0.97] |
| 300 | 7.67 [5.44, 8.49] | 48 | 0.95 [0.92, 0.96] |
| 1000 | 8.88 [7.53, 10.82] | 48 | 0.94 [0.92, 0.96] |
| 3000 | 10.38 [8.74, 12.04] | 48 | 0.93 [0.91, 0.96] |

## 2  Where the evidence is, by group

Share of all photos' evidence held by the group (ratio of sums), against its share of the area.  Sensitive = evidence density above the photo's average at 5 or more of the 8 scales.

| group | photos | sensitive in | share of area | 1 km | 3 km | 10 km | 30 km | 100 km | 300 km | 1000 km | 3000 km |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sky | 30 | 1 | 15% | 7% | 5% | 5% | 6% | 6% | 7% | 7% | 7% |
| vegetation | 41 | 15 | 18% | 11% | 10% | 12% | 12% | 12% | 14% | 15% | 17% |
| terrain and water | 20 | 12 | 7% | 7% | 7% | 8% | 7% | 7% | 10% | 10% | 10% |
| buildings and structures | 42 | 25 | 22% | 32% | 35% | 35% | 35% | 35% | 33% | 31% | 30% |
| ground and roads | 21 | 4 | 4% | 3% | 2% | 3% | 3% | 3% | 3% | 3% | 3% |
| signs and street objects | 24 | 13 | 2% | 5% | 4% | 4% | 4% | 4% | 4% | 4% | 3% |
| vehicles | 10 | 5 | 2% | 1% | 1% | 2% | 2% | 2% | 2% | 2% | 2% |
| people and animals | 27 | 15 | 11% | 9% | 10% | 9% | 9% | 8% | 7% | 7% | 8% |
| indoor and objects | 13 | 6 | 6% | 5% | 6% | 6% | 5% | 5% | 4% | 4% | 4% |
| other | 48 | 33 | 13% | 19% | 19% | 17% | 17% | 17% | 17% | 16% | 16% |

## 3  The sensitive set

Sensitive players per photo (count: photos): 0: 2, 1: 2, 2: 15, 3: 21, 4: 6, 5: 2

Cross-fitted: players selected with the rule on one seed half, their evidence read on the other half.

| r km | share of the photos' evidence in the selected players | their share of the area |
|---|---|---|
| 1 | 59% [52, 68] | 32% [28, 37] |
| 3 | 58% [52, 67] | 32% [28, 37] |
| 10 | 60% [53, 68] | 32% [28, 37] |
| 30 | 58% [52, 66] | 32% [28, 37] |
| 100 | 57% [50, 65] | 32% [28, 37] |
| 300 | 54% [47, 62] | 32% [28, 37] |
| 1000 | 52% [46, 59] | 32% [28, 37] |
| 3000 | 52% [46, 59] | 32% [28, 37] |
