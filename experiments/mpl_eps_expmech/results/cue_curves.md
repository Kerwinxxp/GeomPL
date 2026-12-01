# Per-cue mPL vs epsilon (GeoRanker, mechanism-aware attacker, region channel)

One cue re-rendered at a time; the others stay original. mPL in nats / 1000 km; ceiling = original image's evidence in that cue's region.

| image | cue | category | region | mean mPL @ eps 0.5 / 5 / 50 | max mPL @ 0.5 / 5 / 50 | knee eps* | ceiling mean | plateau / ceiling | naive mean @ 0.5 / 50 | true-city evidence (nats) |
|---|---|---|---|---|---|---|---|---|---|---|
| Slovenia | Building with Arches | architecture | 0.005 | 0.007 / 0.030 / 0.032 | 0.023 / 0.271 / 1.214 | 1.48 | 0.098 | 33% | 0.068 / 0.037 | +0.21 |
| Slovenia | Forested Area | vegetation | 0.218 | 0.094 / 0.368 / 0.437 | 0.245 / 1.977 / 7.351 | 1.37 | 0.766 | 57% | 0.551 / 0.472 | +1.79 |
| Slovenia | **all cues together** | - | 0.218 | 0.100 / 0.603 / 0.753 | 0.259 / 2.349 / 11.593 | 1.88 | 0.982 | 77% | 0.664 / 0.793 | +2.37 |
| Paris, France | windows and shutters | architecture | 0.026 | 0.009 / 0.046 / 0.074 | 0.032 / 0.418 / 2.837 | 3.22 | 0.230 | 32% | 0.106 / 0.090 | +0.29 |
| Paris, France | buildings | architecture | 0.232 | 0.086 / 0.509 / 0.767 | 0.237 / 2.381 / 12.658 | 2.62 | 0.924 | 83% | 0.588 / 0.843 | +3.64 |
| Paris, France | **all cues together** | - | 0.232 | 0.091 / 0.560 / 0.719 | 0.244 / 2.359 / 9.571 | 1.97 | 0.923 | 78% | 0.609 / 0.778 | +3.08 |
| Wolsztyn, Poland | Red tile roofs | architecture | 0.007 | 0.031 / 0.140 / 0.223 | 0.080 / 1.191 / 6.619 | 3.25 | 0.234 | 95% | 0.163 / 0.238 | +0.77 |
| Wolsztyn, Poland | Building with balconies | landmarks/buildings | 0.047 | 0.079 / 0.335 / 0.403 | 0.208 / 1.674 / 6.311 | 1.35 | 0.533 | 76% | 0.434 / 0.443 | +2.46 |
| Wolsztyn, Poland | **all cues together** | - | 0.047 | 0.076 / 0.344 / 0.454 | 0.196 / 1.724 / 5.963 | 1.62 | 0.587 | 77% | 0.425 / 0.491 | +2.55 |
