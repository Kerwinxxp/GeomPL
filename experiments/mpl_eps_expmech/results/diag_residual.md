# Residual-information diagnostic (E1 pilot images)

Medians over the 10 images of each category; p = belief in the true city (137 merged cities; uniform = 0.0073); evidence = log p - log p_blank; hit = top-1 within 200 km.

## georanker

| category | version | median p(true) | median evidence (nats) | median rank | hit@200km |
|---|---|---|---|---|---|
| environment | original | 0.049 | +2.32 | 1 | 60% |
| environment | gray_target | 0.041 | +2.04 | 4 | 50% |
| environment | gray_all | 0.054 | +2.33 | 1 | 60% |
| environment | sd_all | 0.046 | +2.08 | 1 | 60% |
| environment | only_target | 0.010 | +0.62 | 15 | 20% |
| environment | blank | 0.005 | +0.00 | 98 | 0% |
| architecture | original | 0.112 | +2.94 | 2 | 60% |
| architecture | gray_target | 0.049 | +1.75 | 4 | 40% |
| architecture | gray_all | 0.036 | +1.45 | 5 | 30% |
| architecture | sd_all | 0.021 | +1.16 | 10 | 30% |
| architecture | only_target | 0.018 | +1.01 | 10 | 50% |
| architecture | blank | 0.007 | +0.00 | 70 | 0% |
| commercial/cultural | original | 0.031 | +1.31 | 8 | 40% |
| commercial/cultural | gray_target | 0.013 | +0.38 | 17 | 30% |
| commercial/cultural | gray_all | 0.010 | +0.05 | 20 | 30% |
| commercial/cultural | sd_all | 0.012 | +0.50 | 16 | 20% |
| commercial/cultural | only_target | 0.011 | +0.22 | 16 | 20% |
| commercial/cultural | blank | 0.006 | +0.00 | 76 | 0% |

## streetclip

| category | version | median p(true) | median evidence (nats) | median rank | hit@200km |
|---|---|---|---|---|---|
| environment | original | 0.168 | +2.98 | 2 | 70% |
| environment | gray_target | 0.079 | +2.53 | 2 | 60% |
| environment | gray_all | 0.036 | +2.09 | 6 | 60% |
| environment | sd_all | 0.037 | +2.19 | 2 | 50% |
| environment | only_target | 0.041 | +1.73 | 8 | 0% |
| environment | blank | 0.005 | +0.00 | 59 | 0% |
| architecture | original | 0.094 | +2.12 | 3 | 30% |
| architecture | gray_target | 0.074 | +2.36 | 4 | 40% |
| architecture | gray_all | 0.063 | +1.94 | 4 | 40% |
| architecture | sd_all | 0.056 | +2.09 | 4 | 30% |
| architecture | only_target | 0.012 | +1.22 | 16 | 20% |
| architecture | blank | 0.004 | +0.00 | 78 | 0% |
| commercial/cultural | original | 0.340 | +4.24 | 2 | 40% |
| commercial/cultural | gray_target | 0.100 | +2.92 | 2 | 30% |
| commercial/cultural | gray_all | 0.133 | +3.77 | 2 | 40% |
| commercial/cultural | sd_all | 0.133 | +2.88 | 4 | 40% |
| commercial/cultural | only_target | 0.007 | +0.74 | 42 | 20% |
| commercial/cultural | blank | 0.004 | +0.00 | 62 | 0% |

