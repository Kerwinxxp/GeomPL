# Cue extraction v2 validation (pilot: 29 images)

Retained evidence = (log p(true) after graying the cue union - log p_blank(true)) / (same for the original), per image; medians. Hit = top-1 within 200 km. Coverage = dilated mask share of the frame.

| attacker | state | coverage | evidence (nats) | retained share | hit@200km |
|---|---|---|---|---|---|
| georanker | original | - | +2.50 | 100% (n=23) | 55% |
| georanker | old_removed | 0.23 | +1.42 | 86% (n=23) | 41% |
| georanker | v2_removed | 0.97 | +0.10 | 2% (n=23) | 7% |
| streetclip | original | - | +3.34 | 100% (n=27) | 48% |
| streetclip | old_removed | 0.23 | +2.45 | 93% (n=27) | 48% |
| streetclip | v2_removed | 0.97 | +0.00 | 0% (n=27) | 3% |

Grounded local clues by category: vegetation 53, sky/weather 37, road/infrastructure 37, people/clothing 34, architecture 34, terrain/water 25, landmarks/buildings 21, commercial/cultural 19, text/signage 11, vehicles/license plates 7, other 3
Local (grounded) / global clues: 281 / 35
