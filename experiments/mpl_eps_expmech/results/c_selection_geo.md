# Experiment C image selection

Rule: shortest prefix of v2 cues (ordered by mean relative evidence drop per area, georanker; drops clipped at 100%) whose mean relative drop >= 50%, with dilated coverage <= 30%.

- images with v2 cues: 200; with usable evidence (e0 > 0.5 for >= 1 attacker): 174
- selected (concentrated): 47 (27%)
- selected: median cues 2, median coverage 0.14, median mean drop 75%
- confirmed with the location-free SD re-render (GeoRanker drop >= 30%): 42 of 47; median re-render drop 72%
