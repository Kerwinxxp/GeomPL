# V1 residual-clue mining (E1 pilot images)

29 unique images. Evidence = log p(true) - log p_blank(true) in nats; hit = top-1 (or GPT-4o estimate) within 200 km. Medians over images.

| state | mask coverage | GeoRanker evidence | GeoRanker hit | StreetCLIP evidence | StreetCLIP hit | GPT-4o error (km) | GPT-4o hit | GPT-4o local / global clues |
|---|---|---|---|---|---|---|---|---|
| original | 0.00 | +2.50 | 55% | +3.34 | 48% | 233 | 45% | 3 / 1 |
| existing cues removed | 0.23 | +1.42 | 41% | +2.45 | 48% | 177 | 52% | 3 / 1 |
| + mining round 1 | 0.70 | +0.62 | 17% | +1.21 | 21% | 1562 | 21% | 2 / 1 |
| + mining round 2 | 0.80 | +0.24 | 7% | +0.37 | 17% | 5764 | 10% | 2 / 1 |
| + mining round 3 | 0.86 | +0.14 | 3% | +0.38 | 14% | 6627 | 7% | 2 / 1 |
