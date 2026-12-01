# Leakage of the protected photo read from the attacker model, no mechanism in the posterior (GeoCLIP, 92 photos)

Definitions in protect_model_read.py.  Prior = belief with the sensitive regions erased; posterior = belief on the release.  mPL in nats / 1000 km; expectation over the release, median [IQR] over photos.

## 1  mPL against epsilon

| eps | mean over pairs | largest over pairs | violation probability (mPL > eps) | mean over pairs with the mechanism in the posterior |
|---|---|---|---|---|
| 0.05 | 3.592 [2.058, 5.116] | 822 | 90% [81, 93] | 0.007 |
| 0.5 | 3.449 [1.936, 5.298] | 809 | 36% [23, 48] | 0.061 |
| 1 | 3.479 [1.866, 5.345] | 800 | 19% [13, 28] | 0.111 |
| 2 | 3.495 [1.829, 5.293] | 770 | 12% [8, 16] | 0.170 |
| 5 | 3.468 [1.783, 5.418] | 769 | 6% [4, 8] | 0.285 |
| 10 | 3.516 [1.760, 5.449] | 750 | 4% [3, 5] | 0.395 |
| 20 | 3.560 [1.755, 5.536] | 743 | 2% [2, 3] | 0.561 |
| 50 | 3.574 [1.762, 5.626] | 754 | 1% [1, 2] | 0.821 |

- unprotected photo (posterior = belief on the original): mean over pairs, median 4.383; largest, median 863; violation probability at eps 0.05: 93%, eps 0.5: 46%, eps 1: 26%, eps 2: 14%, eps 5: 7%, eps 10: 5%, eps 20: 3%, eps 50: 2%

## 2  Does the release point at the true place?

Evidence the released regions add for the true place against the ring at r km (nats, summed over photos; positive = toward the true place).  Last row: the same regions in the original photo.

| eps | 1 km | 3 km | 10 km | 30 km | 100 km | 300 km | 1000 km | 3000 km |
|---|---|---|---|---|---|---|---|---|
| 0.05 | 2.1 | 7.2 | 22.4 | 41.2 | 47.2 | 56.9 | 74.1 | 70.8 |
| 0.5 | 2.9 | 9.1 | 26.7 | 48.1 | 57.2 | 74.6 | 102.6 | 118.0 |
| 1 | 3.4 | 10.2 | 29.5 | 53.0 | 64.2 | 86.9 | 121.6 | 146.5 |
| 2 | 3.8 | 11.3 | 32.5 | 58.5 | 71.7 | 99.5 | 140.5 | 171.4 |
| 5 | 4.5 | 13.2 | 37.6 | 66.8 | 82.7 | 116.3 | 163.5 | 196.9 |
| 10 | 5.0 | 14.9 | 41.9 | 73.3 | 91.0 | 127.5 | 177.0 | 210.3 |
| 20 | 5.5 | 16.4 | 45.7 | 78.7 | 97.8 | 136.0 | 186.2 | 219.0 |
| 50 | 6.0 | 18.1 | 49.5 | 84.0 | 104.1 | 143.5 | 193.9 | 225.9 |
| unprotected | 15.5 | 66.1 | 163.6 | 221.6 | 273.9 | 353.8 | 451.9 | 535.3 |
