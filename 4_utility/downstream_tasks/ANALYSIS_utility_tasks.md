# Downstream-task utility of the mechanism-A releases: 200 photos (loc200 run)

Agreement of the task's answer on the release with its answer on the original photo (%; original = 100), mean over photos [95% bootstrap interval over photos].  Each photo: mean over its 4 releases per eps.  Definitions in tasks.py and analyze_tasks.py (fixed before any number was computed).

## Summary

| task | R (eps -> 0) | eps 0.05 | eps 1 | eps 10 | change eps 10 - 0.05 | photos higher / equal / lower |
|---|---|---|---|---|---|---|
| scene: top-1 label | 30.0 | 28.5 [22.4, 34.8] | 27.4 [21.5, 33.5] | 26.2 [20.8, 31.6] | -2.2 [-6.4, +1.6] | 24 / 148 / 28 |
| scene: top-5 overlap | 32.1 | 32.0 [27.7, 36.5] | 32.6 [28.4, 36.8] | 34.5 [30.3, 38.7] | +2.5 [+0.7, +4.5] | 70 / 83 / 47 |
| scene: indoor / outdoor | 86.0 | 85.8 [80.5, 90.0] | 84.5 [79.5, 89.0] | 85.1 [80.4, 89.1] | -0.6 [-2.9, +1.6] | 11 / 173 / 16 |
| objects outside the redrawn regions (box F1) | 61.0 | 57.2 [48.4, 66.4] | 56.9 [48.3, 65.9] | 57.1 [48.3, 66.2] | -1.5 [-4.7, +1.5] | 16 / 48 / 15 |
| objects inside the redrawn regions (box F1) | 6.3 | 5.4 [3.0, 8.2] | 4.8 [2.6, 7.5] | 5.5 [2.9, 8.5] | +0.2 [-0.9, +1.4] | 12 / 149 / 12 |
| objects: categories in the frame (F1) | 49.0 | 48.8 [43.5, 54.7] | 50.2 [44.8, 55.8] | 49.5 [44.5, 54.7] | +0.7 [-2.2, +3.6] | 51 / 99 / 50 |
| people: count bin | 38.5 | 38.8 [32.7, 45.5] | 36.8 [30.9, 43.2] | 41.0 [35.1, 46.9] | +2.2 [-2.1, +6.5] | 37 / 136 / 27 |
| attributes: mean of 6 questions | 71.2 | 71.0 [68.1, 73.8] | 71.9 [69.1, 74.5] | 74.4 [71.5, 77.0] | +3.4 [+2.0, +4.7] | 85 / 74 / 41 |
| attribute: indoor outdoor | 95.5 | 94.9 [91.6, 97.6] | 95.0 [91.8, 97.8] | 95.6 [92.6, 98.1] | +0.8 [-0.1, +2.0] | 3 / 196 / 1 |
| attribute: time of day | 89.5 | 89.6 [85.1, 93.5] | 88.9 [84.4, 92.8] | 88.8 [84.5, 92.6] | -0.9 [-2.5, +0.6] | 7 / 183 / 10 |
| attribute: weather | 84.0 | 83.8 [78.2, 88.8] | 85.5 [80.6, 89.9] | 83.9 [79.0, 88.5] | +0.1 [-2.5, +2.8] | 12 / 173 / 15 |
| attribute: season | 67.0 | 67.2 [61.0, 72.9] | 70.9 [65.0, 76.0] | 70.1 [64.4, 75.4] | +2.9 [-1.4, +7.0] | 32 / 143 / 25 |
| attribute: people | 40.5 | 39.8 [33.5, 46.5] | 39.9 [33.8, 46.2] | 48.0 [41.7, 54.5] | +8.2 [+3.0, +13.2] | 43 / 139 / 18 |
| attribute: subject | 51.0 | 50.5 [43.5, 57.2] | 51.5 [45.0, 57.9] | 59.8 [53.6, 65.4] | +9.2 [+5.1, +13.4] | 46 / 138 / 16 |

Location task (accuracy against the photo's GPS, not agreement; GeoCLIP top-1, as in protect_a_coarse_utility.py; original photo in brackets after the task name):

| task | R (eps -> 0) | eps 0.05 | eps 1 | eps 10 | change eps 10 - 0.05 |
|---|---|---|---|---|---|
| country, within 750 km (original 72.5) | 29.0 | 26.6 [20.9, 32.5] | 32.5 [26.9, 38.2] | 39.5 [34.0, 45.0] | +12.9 [+7.9, +18.3] |
| continent, within 2,500 km (original 88.0) | 47.5 | 46.8 [40.0, 53.6] | 54.9 [48.9, 60.5] | 63.9 [58.2, 69.5] | +17.1 [+12.1, +22.8] |

## All eps (mean %; n = photos with a defined value)

| task | n | R | 0.05 | 0.25 | 0.5 | 1 | 2 | 3.5 | 5 | 7.5 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| scene: top-1 label | 200-200 | 30.0 | 28.5 | 26.1 | 27.3 | 27.4 | 27.8 | 26.2 | 26.2 | 25.5 | 26.2 |
| scene: top-5 overlap | 200-200 | 32.1 | 32.0 | 31.7 | 32.3 | 32.6 | 32.7 | 33.1 | 34.0 | 34.7 | 34.5 |
| scene: indoor / outdoor | 200-200 | 86.0 | 85.8 | 85.0 | 84.2 | 84.5 | 84.5 | 84.9 | 84.9 | 85.6 | 85.1 |
| objects outside the redrawn regions (box F1) | 80-82 | 61.0 | 57.2 | 57.4 | 56.3 | 56.9 | 57.0 | 55.6 | 56.2 | 57.6 | 57.1 |
| objects inside the redrawn regions (box F1) | 174-179 | 6.3 | 5.4 | 5.5 | 5.0 | 4.8 | 5.1 | 5.5 | 5.5 | 5.2 | 5.5 |
| objects: categories in the frame (F1) | 200-200 | 49.0 | 48.8 | 49.9 | 50.1 | 50.2 | 48.5 | 49.1 | 49.7 | 49.2 | 49.5 |
| people: count bin | 200-200 | 38.5 | 38.8 | 38.0 | 38.9 | 36.8 | 38.6 | 39.1 | 43.5 | 41.4 | 41.0 |
| attributes: mean of 6 questions | 200-200 | 71.2 | 71.0 | 71.6 | 71.6 | 71.9 | 72.2 | 73.0 | 73.1 | 73.2 | 74.4 |
| attribute: indoor outdoor | 200-200 | 95.5 | 94.9 | 95.2 | 94.6 | 95.0 | 95.0 | 95.0 | 94.4 | 95.5 | 95.6 |
| attribute: time of day | 200-200 | 89.5 | 89.6 | 89.5 | 89.4 | 88.9 | 89.2 | 90.0 | 89.1 | 89.0 | 88.8 |
| attribute: weather | 200-200 | 84.0 | 83.8 | 85.1 | 85.4 | 85.5 | 84.6 | 84.4 | 84.6 | 83.0 | 83.9 |
| attribute: season | 200-200 | 67.0 | 67.2 | 69.1 | 68.0 | 70.9 | 69.2 | 70.4 | 68.8 | 68.5 | 70.1 |
| attribute: people | 200-200 | 40.5 | 39.8 | 39.2 | 39.4 | 39.9 | 42.8 | 43.0 | 45.1 | 45.4 | 48.0 |
| attribute: subject | 200-200 | 51.0 | 50.5 | 51.2 | 52.6 | 51.5 | 52.6 | 55.2 | 56.5 | 57.6 | 59.8 |

Change with eps (definition): the 95% interval of the eps 10 - eps 0.05 difference excludes 0.  Changes with eps: scene: top-5 overlap, attributes: mean of 6 questions, attribute: people, attribute: subject.
