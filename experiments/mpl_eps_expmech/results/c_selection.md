# Experiment C image selection

Rule: shortest prefix of v2 cues (ordered by mean relative evidence drop per area, GeoRanker and StreetCLIP) whose mean relative drop >= 50%, with dilated coverage <= 30%.

- images with v2 cues: 200; with usable evidence (e0 > 0.5 for >= 1 attacker): 195
- selected (concentrated): 55 (28%)
- selected: median cues 2, median coverage 0.16, median mean drop 71%
