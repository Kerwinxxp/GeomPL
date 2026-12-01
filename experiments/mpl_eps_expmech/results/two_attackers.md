# mPL vs epsilon for two attacker models (experiment C, region channel)

Medians over images, nats / 1000 km. naive = release taken at face value (original formula); aware = attacker knows the mechanism.

## georanker (42 images)

| eps | naive mean | aware mean | naive max | aware max | bound |
|---|---|---|---|---|---|
| 0.05 | 0.179 | 0.005 | 33.29 | 0.010 | 0.05 |
| 0.19 | 0.174 | 0.018 | 33.61 | 0.041 | 0.19 |
| 0.5 | 0.170 | 0.043 | 32.34 | 0.118 | 0.5 |
| 1.1 | 0.163 | 0.070 | 31.10 | 0.235 | 1.1 |
| 1.9 | 0.151 | 0.084 | 29.11 | 0.329 | 1.9 |
| 5 | 0.140 | 0.107 | 27.35 | 0.653 | 5 |
| 11 | 0.140 | 0.119 | 24.83 | 1.109 | 11 |
| 19 | 0.132 | 0.115 | 23.50 | 1.606 | 19 |
| 50 | 0.134 | 0.121 | 23.97 | 3.102 | 50 |

- original image: mean 0.336, max 42.79

## streetclip (42 images)

| eps | naive mean | aware mean | naive max | aware max | bound |
|---|---|---|---|---|---|
| 0.05 | 0.658 | 0.005 | 219.49 | 0.013 | 0.05 |
| 0.19 | 0.663 | 0.019 | 223.35 | 0.054 | 0.19 |
| 0.5 | 0.656 | 0.049 | 218.89 | 0.168 | 0.5 |
| 1.1 | 0.575 | 0.083 | 217.11 | 0.395 | 1.1 |
| 1.9 | 0.539 | 0.111 | 201.54 | 0.751 | 1.9 |
| 5 | 0.493 | 0.187 | 198.55 | 1.789 | 5 |
| 11 | 0.494 | 0.260 | 184.24 | 3.815 | 11 |
| 19 | 0.486 | 0.302 | 179.07 | 6.954 | 19 |
| 50 | 0.494 | 0.345 | 172.53 | 16.042 | 50 |

- original image: mean 0.675, max 196.53

