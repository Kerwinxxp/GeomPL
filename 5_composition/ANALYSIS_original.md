# Composition of the two TRUE cues of the original photo: 65 two-cue photos

Step-2 coalition renders (location-free inpainting of the removed players, 4 seeds marginalised), the same frozen GeoCLIP and candidates.  E_ij = evidence of both cues together, S = E_i + E_j = the two cues' evidence each without the other.  Definitions in analyze_original.py.  Median [quartiles] over photos unless stated.

## Primary: the other players kept (as in the real photo)

| reading | median [quartiles] | mean [95% bootstrap] |
|---|---|---|
| slope of E_ij on S | 0.73 [0.66, 0.83] | 0.75 [0.72, 0.78] |
| R^2 | 0.94 [0.89, 0.96] | |
| rms(I) / rms(S) | 0.29 [0.23, 0.39] | |
| L_ij (both together) | 3.73 [2.16, 5.89] | |
| L_S = L(E_i + E_j) | 5.44 [2.68, 8.25] | |
| L_i + L_j | 6.06 [3.36, 8.93] | |
| L_ij / L_S | 0.79 [0.70, 0.89] | 0.79 [0.76, 0.83] |
| L_ij / (L_i + L_j) | 0.71 [0.63, 0.76] | |
| Shapley: L(phi_i), cue i | 2.37 [1.06, 3.98] | (alone: 3.24) |
| Shapley: L(phi_j), cue j | 1.59 [0.95, 2.65] | (alone: 2.34) |
| Shapley: L(phi_i) + L(phi_j) | 4.36 | (both together L_ij: 3.73) |

- photos with slope > 1: 2 / 65; with L_ij > L_S: 4 / 65

By scale, median over photos (nats): signed evidence E(true) - mean E(ring r)

| field | 1 km | 3 km | 10 km | 30 km | 100 km | 300 km | 1000 km | 3000 km |
|---|---|---|---|---|---|---|---|---|
| E_ij (both) | +0.06 | +0.27 | +0.93 | +1.54 | +1.82 | +2.61 | +2.86 | +3.69 |
| S = E_i + E_j | +0.10 | +0.38 | +1.16 | +1.60 | +2.19 | +3.22 | +4.00 | +4.45 |
| interaction | -0.03 | -0.11 | -0.21 | -0.43 | -0.48 | -0.61 | -0.62 | -0.92 |

## Secondary: the other players removed

| reading | median [quartiles] | mean [95% bootstrap] |
|---|---|---|
| slope of E_ij on S | 0.63 [0.56, 0.71] | 0.64 [0.61, 0.67] |
| R^2 | 0.81 [0.73, 0.88] | |
| rms(I) / rms(S) | 0.49 [0.42, 0.56] | |
| L_ij (both together) | 6.48 [5.18, 9.81] | |
| L_S = L(E_i + E_j) | 9.10 [6.63, 12.60] | |
| L_i + L_j | 10.41 [7.25, 13.01] | |
| L_ij / L_S | 0.72 [0.63, 0.83] | 0.74 [0.70, 0.78] |
| L_ij / (L_i + L_j) | 0.66 [0.59, 0.73] | |
| Shapley: L(phi_i), cue i | 3.65 [2.45, 6.11] | (alone: 5.14) |
| Shapley: L(phi_j), cue j | 3.25 [2.23, 4.79] | (alone: 4.51) |
| Shapley: L(phi_i) + L(phi_j) | 7.48 | (both together L_ij: 6.48) |

- photos with slope > 1: 0 / 65; with L_ij > L_S: 2 / 65

By scale, median over photos (nats): signed evidence E(true) - mean E(ring r)

| field | 1 km | 3 km | 10 km | 30 km | 100 km | 300 km | 1000 km | 3000 km |
|---|---|---|---|---|---|---|---|---|
| E_ij (both) | +0.13 | +0.62 | +2.03 | +2.69 | +3.38 | +4.99 | +5.48 | +5.90 |
| S = E_i + E_j | +0.13 | +0.74 | +2.35 | +3.50 | +4.29 | +5.14 | +5.67 | +5.80 |
| interaction | -0.03 | -0.04 | -0.26 | -0.48 | -0.53 | -0.68 | -0.55 | -0.06 |

For comparison, stage 1 (the two DECOYS of the mechanism, same photos): slope median 0.85.

Hypotheses before the run: slope 1 if the attacker reads the cues as conditionally independent evidence; the user's expectation was reinforcement (slope > 1).
