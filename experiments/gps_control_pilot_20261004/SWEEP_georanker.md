# mPL vs epsilon, local GPS-conditioned regeneration, mechanism-aware attacker (georanker), region channel

Images: the 12 stage-3 images (a subset of the 42 Experiment-C images); 150-location support; one release per location; definitions in analyze_sweep.py.


## GPS kNN photos (12 images)

| eps | mean-pair mPL median [IQR] | max-pair mPL median [IQR] | face-value mean-pair | bound |
|---|---|---|---|---|
| 0.05 | 0.002 [0.001, 0.004] | 0.005 [0.003, 0.008] | 0.108 | 0.05 |
| 0.19 | 0.009 [0.005, 0.014] | 0.021 [0.011, 0.032] | 0.109 | 0.19 |
| 0.5 | 0.022 [0.011, 0.033] | 0.058 [0.035, 0.093] | 0.108 | 0.5 |
| 1.1 | 0.036 [0.019, 0.053] | 0.116 [0.089, 0.180] | 0.106 | 1.1 |
| 1.9 | 0.044 [0.026, 0.067] | 0.183 [0.152, 0.238] | 0.104 | 1.9 |
| 5 | 0.055 [0.047, 0.074] | 0.407 [0.334, 0.530] | 0.102 | 5 |
| 11 | 0.068 [0.053, 0.081] | 0.706 [0.626, 1.086] | 0.102 | 11 |
| 19 | 0.070 [0.050, 0.088] | 1.145 [0.792, 1.580] | 0.097 | 19 |
| 50 | 0.076 [0.054, 0.094] | 2.143 [1.764, 2.840] | 0.099 | 50 |

- knee eps* (half of the eps=50 mean-pair value): median 1.50
- plateau (mean-pair at eps=50): median 0.076 = 26% of the original image's region evidence (mean-pair 0.313, max-pair 49.589)
- exterior leakage (erase vs uniform, outside the guarantee): mean-pair 0.299
- monotone curves: 10/12

## city name (text) (12 images)

| eps | mean-pair mPL median [IQR] | max-pair mPL median [IQR] | face-value mean-pair | bound |
|---|---|---|---|---|
| 0.05 | 0.003 [0.001, 0.004] | 0.006 [0.002, 0.008] | 0.114 | 0.05 |
| 0.19 | 0.010 [0.004, 0.015] | 0.022 [0.009, 0.032] | 0.114 | 0.19 |
| 0.5 | 0.023 [0.011, 0.038] | 0.064 [0.031, 0.090] | 0.109 | 0.5 |
| 1.1 | 0.034 [0.022, 0.064] | 0.122 [0.090, 0.185] | 0.101 | 1.1 |
| 1.9 | 0.040 [0.030, 0.078] | 0.191 [0.144, 0.245] | 0.101 | 1.9 |
| 5 | 0.046 [0.039, 0.096] | 0.453 [0.304, 0.575] | 0.095 | 5 |
| 11 | 0.057 [0.043, 0.099] | 0.824 [0.484, 1.128] | 0.094 | 11 |
| 19 | 0.063 [0.046, 0.095] | 1.231 [0.769, 1.722] | 0.092 | 19 |
| 50 | 0.067 [0.050, 0.099] | 2.023 [1.528, 3.229] | 0.087 | 50 |

- knee eps* (half of the eps=50 mean-pair value): median 1.04
- plateau (mean-pair at eps=50): median 0.067 = 22% of the original image's region evidence (mean-pair 0.313, max-pair 49.589)
- exterior leakage (erase vs uniform, outside the guarantee): mean-pair 0.299
- monotone curves: 8/12
