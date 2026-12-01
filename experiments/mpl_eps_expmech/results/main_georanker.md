# Main result: mPL vs epsilon, mechanism-aware attacker, REGION CHANNEL, likelihood = georanker (42 images)

| eps | mean-pair mPL median [IQR] | max-pair mPL median | face-value mean-pair | bound |
|---|---|---|---|---|
| 0.05 | 0.005 [0.003, 0.007] | 0.010 | 0.179 | 0.05 |
| 0.19 | 0.018 [0.010, 0.029] | 0.041 | 0.174 | 0.19 |
| 0.5 | 0.043 [0.023, 0.077] | 0.118 | 0.170 | 0.5 |
| 1.1 | 0.070 [0.033, 0.153] | 0.235 | 0.163 | 1.1 |
| 1.9 | 0.084 [0.035, 0.196] | 0.329 | 0.151 | 1.9 |
| 5 | 0.107 [0.044, 0.266] | 0.653 | 0.140 | 5 |
| 11 | 0.119 [0.053, 0.343] | 1.109 | 0.140 | 11 |
| 19 | 0.115 [0.058, 0.352] | 1.606 | 0.132 | 19 |
| 50 | 0.121 [0.062, 0.349] | 3.102 | 0.134 | 50 |

- monotone curves (no dip larger than 1% of the plateau): 27/42; median Spearman(mPL, eps) = 1.000
- knee eps* (half of the eps=50 value): median 1.12 (IQR 0.63-1.86)
- plateau (mean-pair at eps=50): median 0.121 (IQR 0.062-0.349); = 51% of the original image's REGION evidence (0.336; the ceiling for a perfect renderer)
- exterior leakage (erase image vs uniform prior, outside the guarantee): median 0.230
- slack to the bound (median mPL / eps): eps=0.05: 0.10, eps=0.5: 0.09, eps=1.9: 0.04
