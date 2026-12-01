# Protection of the cue table's regions (GeoCLIP, 92 photos)

Definitions in protect_analyze.py.  Decoy place + redraw of the sensitive regions; mechanism-aware attacker.

Protected area per photo: median 39%.  Distinct releases per photo: median 177 for 215 candidate places.

## 1  Leakage of the protected regions against epsilon (nats / 1000 km)

| eps | mean over pairs, median [IQR] | max over pairs, median [IQR] | photos with max <= eps |
|---|---|---|---|
| 0.05 | 0.007 [0.004, 0.008] | 0.016 [0.008, 0.020] | 92 / 92 |
| 0.19 | 0.025 [0.013, 0.030] | 0.066 [0.034, 0.080] | 92 / 92 |
| 0.5 | 0.061 [0.031, 0.076] | 0.192 [0.103, 0.234] | 92 / 92 |
| 1.1 | 0.118 [0.060, 0.159] | 0.488 [0.297, 0.586] | 92 / 92 |
| 1.9 | 0.166 [0.081, 0.238] | 0.912 [0.600, 1.106] | 92 / 92 |
| 5 | 0.285 [0.144, 0.406] | 2.468 [1.710, 2.901] | 92 / 92 |
| 11 | 0.412 [0.244, 0.584] | 5.111 [3.630, 6.075] | 92 / 92 |
| 19 | 0.550 [0.312, 0.767] | 9.113 [7.025, 10.477] | 92 / 92 |
| 50 | 0.821 [0.409, 1.167] | 23.769 [16.566, 27.227] | 92 / 92 |

- curves that rise with eps: 92 / 92
- the same regions unprotected (original photo against E): mean over pairs, median 4.383; max over pairs, median 863.3

## 2  Evidence the protection does not touch

Evidence for the true location against the ring at r km (nats), summed over photos.

| r km | original photo | outside the protected regions | share left |
|---|---|---|---|
| 1 | 38.3 | 22.8 | 60% |
| 3 | 131.4 | 65.3 | 50% |
| 10 | 254.1 | 90.4 | 36% |
| 30 | 340.2 | 118.6 | 35% |
| 100 | 433.8 | 159.9 | 37% |
| 300 | 567.6 | 213.7 | 38% |
| 1000 | 723.6 | 271.7 | 38% |
| 3000 | 878.0 | 342.7 | 39% |
