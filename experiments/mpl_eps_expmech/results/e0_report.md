# E0 renderer check (GeoRanker, SD1.5 text-conditioned inpainting)

Decoy gain g(c') = log q_{c'}(c') - mean over the other renders of log q(c'), in nats; per image averaged within each distance class, then median over images (95% bootstrap CI). Pass: far median > 0 and >= 70% of images positive.

| category | n | self | near (<500 km) | mid | far (>=2000 km) | far >0 | seed noise | orig - erase (true city) | pass |
|---|---|---|---|---|---|---|---|---|---|
| environment | 10 | +0.116 [+0.03, +0.41] | +0.013 [-0.01, +0.17] | +0.030 [-0.05, +0.14] | +0.183 [-0.01, +0.98] | 70% | 0.400 | +0.179 | yes |
| architecture | 10 | +0.119 [+0.01, +0.71] | +0.066 [-0.37, +0.90] | +0.446 [+0.03, +1.23] | +0.581 [+0.13, +2.80] | 90% | 0.661 | +0.085 | yes |
| commercial/cultural | 10 | +0.009 [-0.15, +0.11] | +0.033 [-0.02, +0.15] | +0.094 [+0.01, +0.35] | -0.062 [-0.10, +0.12] | 30% | 0.198 | +0.043 | no |
