# Leakage of the protected photo read from the attacker model, no mechanism in the posterior (GeoCLIP, 46 photos)

Definitions in protect_model_read.py.  Prior = belief with the sensitive regions erased; posterior = belief on the release.  mPL in nats / 1000 km; expectation over the release, median [IQR] over photos.

## 1  mPL against epsilon

| eps | mean over pairs | largest over pairs | violation probability (mPL > eps) | mean over pairs with the mechanism in the posterior |
|---|---|---|---|---|
| 0.05 | 3.170 [2.356, 4.622] | 714 | 90% [84, 92] | 0.006 |
| 0.5 | 3.243 [2.243, 4.642] | 711 | 32% [24, 41] | 0.053 |
| 1 | 3.210 [2.055, 4.596] | 725 | 18% [15, 23] | 0.093 |
| 2 | 3.077 [2.033, 4.518] | 745 | 10% [9, 14] | 0.147 |
| 5 | 3.067 [2.021, 4.398] | 763 | 5% [5, 7] | 0.246 |
| 10 | 3.080 [2.013, 4.378] | 760 | 4% [3, 5] | 0.349 |
| 20 | 3.030 [2.004, 4.369] | 759 | 2% [2, 3] | 0.472 |
| 50 | 2.991 [1.992, 4.359] | 771 | 1% [1, 2] | 0.654 |

- unprotected photo (posterior = belief on the original): mean over pairs, median 4.223; largest, median 768; violation probability at eps 0.05: 91%, eps 0.5: 40%, eps 1: 23%, eps 2: 13%, eps 5: 7%, eps 10: 4%, eps 20: 3%, eps 50: 2%

## 2  Does the release point at the true place?

Evidence the released regions add for the true place against the ring at r km (nats, summed over photos; positive = toward the true place).  Last row: the same regions in the original photo.

| eps | 1 km | 3 km | 10 km | 30 km | 100 km | 300 km | 1000 km | 3000 km |
|---|---|---|---|---|---|---|---|---|
| 0.05 | 0.1 | 0.1 | 6.8 | 19.2 | 23.6 | 29.0 | 34.2 | 30.3 |
| 0.5 | 0.7 | 1.3 | 8.8 | 22.9 | 27.9 | 36.1 | 47.4 | 51.1 |
| 1 | 1.0 | 2.3 | 10.4 | 25.7 | 31.3 | 41.3 | 56.2 | 63.5 |
| 2 | 1.4 | 3.3 | 12.6 | 29.0 | 35.1 | 46.9 | 64.9 | 74.2 |
| 5 | 1.9 | 4.9 | 16.0 | 34.0 | 41.0 | 54.5 | 75.5 | 85.1 |
| 10 | 2.3 | 6.1 | 18.8 | 37.9 | 45.6 | 60.0 | 82.2 | 91.4 |
| 20 | 2.6 | 7.2 | 21.3 | 41.3 | 49.4 | 64.5 | 87.4 | 95.9 |
| 50 | 2.9 | 8.2 | 23.5 | 44.3 | 52.8 | 68.5 | 91.9 | 99.8 |
| unprotected | 9.1 | 35.8 | 77.6 | 106.7 | 128.9 | 156.8 | 200.6 | 231.9 |
