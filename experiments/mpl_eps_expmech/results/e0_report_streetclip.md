# E0 renderer check (GeoRanker, SD1.5 text-conditioned inpainting)

Decoy gain g(c') = log q_{c'}(c') - mean over the other renders of log q(c'), in nats; per image averaged within each distance class, then median over images (95% bootstrap CI). Pass: far median > 0 and >= 70% of images positive.

| category | n | self | near (<500 km) | mid | far (>=2000 km) | far >0 | seed noise | orig - erase (true city) | pass |
|---|---|---|---|---|---|---|---|---|---|
| environment | 10 | +0.186 [+0.00, +0.70] | +0.085 [-0.02, +0.67] | +0.041 [-0.01, +0.62] | +0.184 [+0.01, +0.83] | 90% | 0.729 | +0.038 | yes |
| architecture | 10 | +0.280 [-0.16, +1.06] | +0.270 [-0.05, +1.50] | +0.667 [+0.01, +2.94] | +1.261 [+0.33, +2.50] | 90% | 0.767 | +0.167 | yes |
| commercial/cultural | 10 | +0.055 [+0.00, +0.46] | +0.062 [-0.02, +0.46] | +0.096 [-0.03, +0.81] | +0.479 [+0.04, +1.04] | 90% | 0.530 | +0.015 | yes |
