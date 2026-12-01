# mPL vs epsilon, local GPS-conditioned regeneration, mechanism-aware attacker (geoclip), region channel

Images: the 12 stage-3 images (a subset of the 42 Experiment-C images); 150-location support; one release per location; definitions in analyze_sweep.py.


## GPS kNN photos (12 images)

| eps | mean-pair mPL median [IQR] | max-pair mPL median [IQR] | face-value mean-pair | bound |
|---|---|---|---|---|
| 0.05 | 0.003 [0.001, 0.005] | 0.008 [0.003, 0.013] | 0.640 | 0.05 |
| 0.19 | 0.013 [0.005, 0.019] | 0.036 [0.012, 0.057] | 0.658 | 0.19 |
| 0.5 | 0.035 [0.013, 0.051] | 0.120 [0.049, 0.166] | 0.689 | 0.5 |
| 1.1 | 0.064 [0.031, 0.091] | 0.315 [0.188, 0.405] | 0.706 | 1.1 |
| 1.9 | 0.093 [0.051, 0.128] | 0.622 [0.433, 0.734] | 0.701 | 1.9 |
| 5 | 0.168 [0.092, 0.203] | 1.723 [1.146, 1.999] | 0.690 | 5 |
| 11 | 0.224 [0.127, 0.286] | 3.505 [2.042, 3.765] | 0.626 | 11 |
| 19 | 0.286 [0.152, 0.337] | 6.179 [3.752, 7.147] | 0.630 | 19 |
| 50 | 0.362 [0.189, 0.420] | 14.790 [10.222, 17.307] | 0.645 | 50 |

- knee eps* (half of the eps=50 mean-pair value): median 5.47
- plateau (mean-pair at eps=50): median 0.362 = 36% of the original image's region evidence (mean-pair 0.701, max-pair 370.963)
- exterior leakage (erase vs uniform, outside the guarantee): mean-pair 2.215
- monotone curves: 12/12

## city name (text) (12 images)

| eps | mean-pair mPL median [IQR] | max-pair mPL median [IQR] | face-value mean-pair | bound |
|---|---|---|---|---|
| 0.05 | 0.003 [0.002, 0.004] | 0.007 [0.005, 0.010] | 0.612 | 0.05 |
| 0.19 | 0.011 [0.008, 0.017] | 0.029 [0.019, 0.045] | 0.611 | 0.19 |
| 0.5 | 0.030 [0.018, 0.040] | 0.101 [0.057, 0.138] | 0.609 | 0.5 |
| 1.1 | 0.061 [0.032, 0.074] | 0.281 [0.174, 0.333] | 0.607 | 1.1 |
| 1.9 | 0.096 [0.044, 0.104] | 0.553 [0.404, 0.674] | 0.609 | 1.9 |
| 5 | 0.157 [0.081, 0.176] | 1.655 [1.199, 1.883] | 0.620 | 5 |
| 11 | 0.237 [0.121, 0.258] | 3.432 [1.948, 4.344] | 0.641 | 11 |
| 19 | 0.292 [0.147, 0.325] | 5.938 [3.112, 7.272] | 0.657 | 19 |
| 50 | 0.367 [0.182, 0.412] | 14.189 [9.143, 19.121] | 0.661 | 50 |

- knee eps* (half of the eps=50 mean-pair value): median 6.17
- plateau (mean-pair at eps=50): median 0.367 = 38% of the original image's region evidence (mean-pair 0.701, max-pair 370.963)
- exterior leakage (erase vs uniform, outside the guarantee): mean-pair 2.215
- monotone curves: 12/12
