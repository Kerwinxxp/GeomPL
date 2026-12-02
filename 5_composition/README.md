# Block 5: Composition of several cues

**Question.** A photo has 2 to 5 sensitive cues. How does the leakage L_all when all cues are released together relate to the leakage L_k when cue k is released alone? Do they add up, or does the strongest one decide?

The project overview is in [HANDOVER.md](../HANDOVER.md). This block reads the cue table of block 1 and the releases of block 2, so it runs after they have finished.

- Code and result tables: this folder
- Large files: `D:/GeoBayes_runs/cue_composition_20261021/` (`<key>/single_e<i>_r<r>_c<k>.png`, `scores/<key>.npz`), written `RUNS/` below
- Every script runs with the uv Python 3.12

## How to run

**GPU part** (finished for 150 photos; normally not rerun):

| Command | What it does | Time |
|---|---|---|
| `./run_stage1.sh` | "Single-cue releases" of the 65 photos with two cues: only cue k is redrawn from its decoy, the other cues are treated as in the reference release R; then GeoCLIP scoring and analysis | about 4 hours |
| `./run_stage2.sh` | The same for the 85 photos with 3 to 5 cues | about 12 hours |
| `./run_extra.sh` | Raises 6 example photos from 4 to 10 draws (used only by the per-photo figure) | not timed separately |

The single-cue releases use the same decoys, seeds and redraw order as the full releases of the main line, so the two can be compared draw by draw.

**CPU part** (can be rerun at any time; the output names are in the table below; `fit_composition.py` takes about 18 minutes because of its 1000 bootstrap resamples, `bayes_composition.py` about 2 minutes, and the plot scripts less):

```bash
PY="$HOME/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe"
"$PY" fit_composition.py
"$PY" bayes_composition.py
"$PY" plot_fit_simple.py
"$PY" plot_group_weights.py
```

## File map

In the order the questions were asked. The final conclusions are the two rows in bold; the rest is how they were reached.

| Script | Question | Output | Conclusion |
|---|---|---|---|
| `render_single.py`, `score_single.py` | Produce and score the single-cue releases | `RUNS/` | |
| `analyze_stage1.py` | Do the evidence fields of two cues add up (regression of F_all on F_1 + F_2)? | `ANALYSIS_stage1.md`, `fig_stage1` | Slightly below additive: slope about 0.8, the same at every ε |
| `plot_mpl_lines.py` | mPL of one cue and of two cues in one figure | `fig_stage1_mpl` | |
| `analyze_original.py` | Do the real cues of the original photo add up? | `ANALYSIS_original.md`, `fig_original` | Also below additive |
| `analyze_stage2.py` | Does the gap from additive grow with the number of cues? | `ANALYSIS_stage2.md`, `fig_stage2` | Yes, the slope falls as the number of cues grows |
| `reliability.py` | Is the gap from additive caused by measurement noise? | `ANALYSIS_reliability.md` | No, the conclusion holds after correction |
| `shapley_composition.py` | What do the Shapley interaction terms show? | `ANALYSIS_shapley.md`, `fig_shapley` | |
| `plot_per_photo.py`, `render_extra.py`, `analyze_all_photos.py` | Photo by photo: mPL of single cues and of all cues | `fig_per_photo`, `ANALYSIS_all_photos.md` | |
| `summary_figure.py` | Summary figure of the above | `fig_summary` | |
| **`fit_composition.py`** | **Fit the composition law L_all = c·(Σ L_k^p)^(1/p)** | `ANALYSIS_fit.md`, `fit_stats.json`, `fig_fit` | **p = 4.85 [4.16, 5.74]: the leakage of the whole image ≈ that of the strongest single cue** |
| `plot_fit_simple.py` | A simplified figure of the previous row | `fig_fit_simple` | |
| `plot_group_weights.py`, `plot_group_weights_whole.py` | Do per-category weights help? | `fig_group_weights`, `fig_group_weights_whole`, `group_weights.json` | No: the weights of all categories lie between 0.5 and 0.7 and their intervals overlap |
| `nnls_check.py` | Does the conclusion change with non-negative least squares on the original scale? | `nnls_check.json` | No |
| **`bayes_composition.py`** | **Another reading: read each cue separately, then add the log posteriors** | `ANALYSIS_bayes.md`, `bayes_stats.json`, `fig_bayes` | **L_B ≈ 0.79·Σ L_k, p = 1.51 [1.45, 1.57]** |

`REPORT_section_composition.md` is a short summary in Chinese, written for a weekly report to the advisor.

## Two readings (the core of this block)

With the same frozen GeoCLIP and the same single-cue releases, "the leakage of all cues together" can be measured in two ways:

| | Whole-image reading L_all | Bayesian combination L_B |
|---|---|---|
| Procedure | The release with all cues is given to GeoCLIP as one image | GeoCLIP sees only the image of each cue alone, which gives F_k; we add them, F_B = F_1 + F_2 + …, and then compute mPL |
| Result | ≈ the strongest single cue (p ≈ 4.9) | ≈ 0.79 × the sum over cues (p ≈ 1.5) |
| Bias | Underestimates: GeoCLIP compresses the whole image into one normalised vector, and strong cues crowd out weak ones | Overestimates: it assumes independent cues, while real cues are redundant |

The true amount of information lies between the two. The Bayesian combination adds evidence by definition, so part of its "near linearity" comes from the combination rule itself. The empirical fact the data adds is that the directions of evidence of the cues agree at a stable level of about 0.8.

**What this means for protection:** suppressing only the strongest cue is not enough against an attacker that combines evidence.

**Not yet decided:** the Bayesian combination changes the attacker's composition rule. Whether it enters the main line of the paper is the project owner's decision.

## How the fit is done

- Data: 150 photos × 9 values of ε × 4 draws = 5400 rows. Each row has L_k for every cue and L_all.
- Models: M0 plain sum; M1 `a·Σ L_k`; M2 `b·max L_k`; M3 `c·(Σ L_k^p)^(1/p)`; M4 per-category weights `Σ α_category·L_k`; M5 per-category weights inside the p-norm `(Σ α_category·L_k^p)^(1/p)`.
- Loss: `(log predicted − log measured)²`, because mPL spans several orders of magnitude.
- Evaluation: 5-fold cross-validation over photos (the 36 rows of one photo never appear in both training and test); the held-out R² is reported.
- Intervals: 1000 resamples of photos with replacement.

## When writing a new script

`import fit_composition` (or `render_single`, `plot_per_photo`) must come **before** `import numpy`, because it mounts the virtual environment. Do not run scripts with `python -I`.
