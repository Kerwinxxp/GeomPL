# Block 3: Measure mPL

**Input:** the releases and the reference release R (block 2). **Output:** the leakage mPL of every photo at every ε. **This is the main result of the paper.**

How it is computed:

1. GeoCLIP scores the original, the reference R and every release on the 215 candidate places, which gives the belief `q = softmax(score / 1.33)`.
2. The evidence of each place: `F(c) = log q_release(c) − log q_R(c)`.
3. mPL: `|F(a) − F(b)| / distance(a, b)` over all pairs of places. The mean and the maximum are reported, in nats per 1000 km.

Run: `./run_mainline.sh mpl` (scoring on the GPU), then `./run_mainline.sh tables` (tables and figures on the CPU). `RUNS/` = `D:/GeoBayes_runs/attacker_first_20261011/`.

| Script | Interpreter | What it does | Output |
|---|---|---|---|
| `protect_a_score.py --corpus loc200` | uv Python 3.12 | GeoCLIP scoring | `RUNS/protect_a_loc200_scores/<key>.npz` |
| `protect_a_analyze.py --corpus loc200` | system python | Computes mPL from the scores and aggregates over photos | `ANALYSIS_protect_a_loc200.md`, `protect_a_loc200_stats.json`, `fig_protect_a_loc200*.png` |
| `plot_walkthrough_a.py` | system python | One photo through blocks 1, 2 and 3; the last figure is the mPL curve | `fig_a_walk_1_cues` … `fig_a_walk_5_mpl` |
| `protect_model_read.py` | imported | Helper functions for reading mPL | |

## Result

200 photos, mean over pairs of places, median over photos:

| ε | 0.05 | 0.5 | 1 | 2 | 5 | 10 | unprotected |
|---|---|---|---|---|---|---|---|
| mPL | 0.49 | 1.51 | 1.91 | 2.07 | 2.68 | 2.75 | 4.54 |

The full table (with quartiles and the maximum version) is in `ANALYSIS_protect_a_loc200.md`.

mPL ≤ ε is not a pass criterion: mPL is measured and compared with ε, not proved to be bounded by it.
