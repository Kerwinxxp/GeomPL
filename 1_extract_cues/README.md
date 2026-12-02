# Block 1: Extract sensitive cues

**Input:** a photo. **Output:** the cue table `cue_table/`, which records the regions of the photo that are sensitive cues. Every later block reads its regions from here.

Three steps: cut the photo into regions → let the attacker score each kind of region → select the sensitive ones by a fixed rule.

Run: `./run_mainline.sh extract` (at the repository root). Large files are in `D:/GeoBayes_runs/attacker_first_20261011/`, written `RUNS/` below.

The "Interpreter" column: `py` = the system `python`; `py312` = the uv Python 3.12; `sam` = `cue_extract/.venv/Scripts/python.exe`.

## 1 Cut the photo into regions

| Script | Interpreter | What it does | Output |
|---|---|---|---|
| `vocab.py` | imported | The fixed vocabulary of 100 words in 9 groups (buildings, vegetation, sky, ...) | |
| `segment.py` | sam | SAM 3 produces masks for every word | `RUNS/masks_raw/<key>.npz` |
| `partition.py` | py | Merges the masks into a partition: every pixel belongs to exactly one region, and the rest goes to "other" | `RUNS/partition/<key>.npz`, `partition_stats.json` |
| `analyze_vocab.py` | imported | Helper functions for the vocabulary masks | |

`segment.py` also defines `RUNS`, `photos()` and `original(key)`, which the other scripts import.

## 2 Let the attacker score the regions

| Script | Interpreter | What it does | Output |
|---|---|---|---|
| `players.py` | py | Groups the regions into "players": the 9 vocabulary groups + other (3 to 9 players per photo) | `RUNS/players/<key>.npz` |
| `render_coalitions.py` | py312 | For every set of players, erases the regions outside the set with SD 1.5 inpainting (4 draws each) | `RUNS/render/<key>/` |
| `score_coalitions.py` | py312 | GeoCLIP scores the original and every redrawn image on the 215 candidate places | `RUNS/scores/<key>.npz` |
| `shapley_groups.py` | py312 | Exact Shapley values: the evidence each player contributes at 8 spatial scales; reliability checks of the measurement | `ANALYSIS_groups.md`, `groups_stats.json`, `RUNS/shapley_groups.json` |

## 3 Select the sensitive cues

| Script | Interpreter | What it does | Output |
|---|---|---|---|
| `cue_table.py` | py | Rule: evidence density above the photo's average at 5 or more of the 8 scales | `cue_table/cue_table.json`, `cue_table/masks/<key>.npz` |

`cue_table.py` is also the reading interface: `load_table()` returns the photos that have sensitive cues, and `sensitive_mask(key)` returns the mask.

## Figures

| Script | Interpreter | Output |
|---|---|---|
| `plot_groups.py` | py | `fig_groups.png` (which categories are sensitive), `fig_groups_examples.png` |
| `viz.py` | py | `fig_partition_1…4.png`, `fig_star_hits.png` (the segmentation only) |

## The photo list (frozen; normally not rerun)

| Script | What it does |
|---|---|
| `photos.py` | Builds the list `RUNS/plan.json` (222 photos, added in 4 batches) and `RUNS/originals/<key>.png`. The rule of every extension is written in the file header |
| `topup_fetch.py`, `topup_stop.py` | The top-up rule and the stopping point of batch 4 (top up until 200 photos have sensitive cues) |

## Key settings

| Setting | Value | Where |
|---|---|---|
| Candidate places | the true place + 8 radii × 8 bearings + 150 fixed places = 215 | `../common/common.py` |
| Temperature | `softmax(score / 1.33)` | the scoring and analysis scripts |
| How a region is erased | SD 1.5 inpainting, 4 seeds per set of players | `render_coalitions.py` |
| Selection rule | evidence density above the photo's average at ≥ 5 of 8 scales | `cue_table.py` |

## Result

200 of the 222 photos have sensitive cues, 459 cues in total. The share of sensitive regions per category and the reliability checks are in `ANALYSIS_groups.md`.
