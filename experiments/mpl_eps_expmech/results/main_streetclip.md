# Main result: mPL vs epsilon, mechanism-aware attacker, REGION CHANNEL, likelihood = streetclip (42 images)

| eps | mean-pair mPL median [IQR] | max-pair mPL median | face-value mean-pair | bound |
|---|---|---|---|---|
| 0.05 | 0.005 [0.003, 0.008] | 0.013 | 0.658 | 0.05 |
| 0.19 | 0.019 [0.012, 0.029] | 0.054 | 0.663 | 0.19 |
| 0.5 | 0.049 [0.031, 0.073] | 0.168 | 0.656 | 0.5 |
| 1.1 | 0.083 [0.054, 0.147] | 0.395 | 0.575 | 1.1 |
| 1.9 | 0.111 [0.077, 0.217] | 0.751 | 0.539 | 1.9 |
| 5 | 0.187 [0.107, 0.306] | 1.789 | 0.493 | 5 |
| 11 | 0.260 [0.142, 0.396] | 3.815 | 0.494 | 11 |
| 19 | 0.302 [0.172, 0.486] | 6.954 | 0.486 | 19 |
| 50 | 0.345 [0.209, 0.547] | 16.042 | 0.494 | 50 |

- monotone curves (no dip larger than 1% of the plateau): 40/42; median Spearman(mPL, eps) = 1.000
- knee eps* (half of the eps=50 value): median 4.52 (IQR 2.92-5.24)
- plateau (mean-pair at eps=50): median 0.345 (IQR 0.209-0.547); = 59% of the original image's REGION evidence (0.675; the ceiling for a perfect renderer)
- exterior leakage (erase image vs uniform prior, outside the guarantee): median 1.567
- slack to the bound (median mPL / eps): eps=0.05: 0.10, eps=0.5: 0.10, eps=1.9: 0.06
