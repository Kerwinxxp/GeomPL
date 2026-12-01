# Cue extraction v2 validation (all: 200 images)

Retained evidence = (log p(true) after graying the cue union - log p_blank(true)) / (same for the original), per image; medians. Hit = top-1 within 200 km. Coverage = dilated mask share of the frame.

| attacker | state | coverage | evidence (nats) | retained share | hit@200km |
|---|---|---|---|---|---|
| georanker | original | - | +3.04 | 100% (n=174) | 62% |
| georanker | old_removed | 0.23 | +2.14 | 92% (n=174) | 51% |
| georanker | v2_removed | 0.99 | +0.07 | 2% (n=174) | 8% |
| streetclip | original | - | +3.94 | 100% (n=180) | 56% |
| streetclip | old_removed | 0.23 | +2.91 | 93% (n=180) | 46% |
| streetclip | v2_removed | 0.99 | +0.14 | 4% (n=180) | 6% |

Grounded local clues by category: vegetation 316, sky/weather 287, road/infrastructure 212, architecture 208, terrain/water 181, people/clothing 159, landmarks/buildings 140, commercial/cultural 83, text/signage 79, vehicles/license plates 43, other 29
Local (grounded) / global clues: 1737 / 116
