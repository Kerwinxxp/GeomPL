# mPL vs epsilon: model output at face value vs mechanism-aware attacker

Local GPS-conditioned regeneration, 12 images, 150-location support, medians over images; definitions in face_value_sweep.py.  Units nats / 1000 km.


## geoclip, GPS kNN photos

| eps | 0.05 | 0.5 | 1.1 | 5 | 50 | original image |
|---|---|---|---|---|---|---|
| aware, mean-pair | 0.00336 | 0.0347 | 0.0641 | 0.168 | 0.362 |  |
| aware, max-pair | 0.00814 | 0.12 | 0.315 | 1.72 | 14.8 |  |
| face value, prior = erase, mean-pair | 0.64 | 0.689 | 0.706 | 0.69 | 0.645 | 0.701 |
| face value, prior = erase, max-pair | 320 | 312 | 314 | 310 | 248 | 371 |
| face value, prior = uniform, mean-pair | 2.25 | 2.26 | 2.28 | 2.31 | 2.35 | 2.44 |
| face value, prior = uniform, max-pair | 1.33e+03 | 1.27e+03 | 1.23e+03 | 1.25e+03 | 1.3e+03 | 1.2e+03 |

## geoclip, city name (text)

| eps | 0.05 | 0.5 | 1.1 | 5 | 50 | original image |
|---|---|---|---|---|---|---|
| aware, mean-pair | 0.00269 | 0.0297 | 0.0608 | 0.157 | 0.367 |  |
| aware, max-pair | 0.00653 | 0.101 | 0.281 | 1.66 | 14.2 |  |
| face value, prior = erase, mean-pair | 0.612 | 0.609 | 0.607 | 0.62 | 0.661 | 0.701 |
| face value, prior = erase, max-pair | 265 | 261 | 256 | 255 | 252 | 371 |
| face value, prior = uniform, mean-pair | 2.28 | 2.26 | 2.24 | 2.25 | 2.3 | 2.44 |
| face value, prior = uniform, max-pair | 1.23e+03 | 1.23e+03 | 1.22e+03 | 1.23e+03 | 1.23e+03 | 1.2e+03 |

## georanker, GPS kNN photos

| eps | 0.05 | 0.5 | 1.1 | 5 | 50 | original image |
|---|---|---|---|---|---|---|
| aware, mean-pair | 0.0024 | 0.0221 | 0.0362 | 0.0551 | 0.0763 |  |
| aware, max-pair | 0.00522 | 0.0581 | 0.116 | 0.407 | 2.14 |  |
| face value, prior = erase, mean-pair | 0.108 | 0.108 | 0.106 | 0.102 | 0.0986 | 0.313 |
| face value, prior = erase, max-pair | 27.6 | 26.8 | 26.1 | 26.5 | 24.2 | 49.6 |
| face value, prior = uniform, mean-pair | 0.372 | 0.369 | 0.336 | 0.351 | 0.32 | 0.552 |
| face value, prior = uniform, max-pair | 69 | 69.7 | 68.1 | 71.7 | 72.6 | 84.5 |

## georanker, city name (text)

| eps | 0.05 | 0.5 | 1.1 | 5 | 50 | original image |
|---|---|---|---|---|---|---|
| aware, mean-pair | 0.00272 | 0.0227 | 0.0337 | 0.0465 | 0.0667 |  |
| aware, max-pair | 0.00552 | 0.0642 | 0.122 | 0.453 | 2.02 |  |
| face value, prior = erase, mean-pair | 0.114 | 0.109 | 0.101 | 0.0949 | 0.0874 | 0.313 |
| face value, prior = erase, max-pair | 26.2 | 25.6 | 26 | 26 | 24.5 | 49.6 |
| face value, prior = uniform, mean-pair | 0.293 | 0.301 | 0.305 | 0.315 | 0.363 | 0.552 |
| face value, prior = uniform, max-pair | 66.1 | 68.5 | 69.5 | 70.1 | 69.6 | 84.5 |
