# Protection of the cue table's regions (GeoCLIP, 46 photos)

Definitions in protect_analyze.py.  Decoy place + redraw of the sensitive regions; mechanism-aware attacker.

Protected area per photo: median 36%.  Distinct releases per photo: median 178 for 215 candidate places.

## 1  Leakage of the protected regions against epsilon (nats / 1000 km)

| eps | mean over pairs, median [IQR] | max over pairs, median [IQR] | photos with max <= eps |
|---|---|---|---|
| 0.05 | 0.006 [0.003, 0.007] | 0.015 [0.009, 0.018] | 46 / 46 |
| 0.19 | 0.023 [0.013, 0.027] | 0.061 [0.035, 0.070] | 46 / 46 |
| 0.5 | 0.053 [0.032, 0.072] | 0.175 [0.111, 0.212] | 46 / 46 |
| 1.1 | 0.099 [0.061, 0.137] | 0.440 [0.303, 0.519] | 46 / 46 |
| 1.9 | 0.144 [0.094, 0.198] | 0.823 [0.633, 0.971] | 46 / 46 |
| 5 | 0.246 [0.167, 0.319] | 2.260 [1.744, 2.723] | 46 / 46 |
| 11 | 0.365 [0.263, 0.479] | 4.994 [3.853, 5.822] | 46 / 46 |
| 19 | 0.466 [0.373, 0.618] | 8.903 [7.100, 10.367] | 46 / 46 |
| 50 | 0.654 [0.511, 0.913] | 22.135 [18.618, 27.167] | 46 / 46 |

- curves that rise with eps: 46 / 46
- the same regions unprotected (original photo against E): mean over pairs, median 4.223; max over pairs, median 767.6

## 2  Evidence the protection does not touch

Evidence for the true location against the ring at r km (nats), summed over photos.

| r km | original photo | outside the protected regions | share left |
|---|---|---|---|
| 1 | 26.2 | 17.1 | 65% |
| 3 | 83.5 | 47.7 | 57% |
| 10 | 140.8 | 63.2 | 45% |
| 30 | 192.1 | 85.4 | 44% |
| 100 | 243.4 | 114.4 | 47% |
| 300 | 297.3 | 140.5 | 47% |
| 1000 | 382.1 | 181.5 | 47% |
| 3000 | 454.5 | 222.6 | 49% |
