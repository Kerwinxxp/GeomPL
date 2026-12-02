# Block 4: Utility, downstream tasks

**Question.** When someone takes a protected release and uses it for another task (recognising the scene, detecting objects, answering attribute questions), are the answers the same as on the original photo?

The project overview is in [HANDOVER.md](../../HANDOVER.md). This experiment reads the releases of block 2, so it runs after that block has finished.

- Code and result tables: this folder
- Large files: `D:/GeoBayes_runs/utility_tasks_20261019/` (`scene/`, `objects/`, `attributes/`, `references/`), written `RUNS/` below
- Every script runs with the uv Python 3.12, written `<py312>` below

## What is measured

im2gps3k has no labels for these tasks, so **the output of a task on the original photo is taken as the reference answer**, and the utility of a release is the rate at which its output agrees with the output on the original (original = 100%). This measures whether protection changed the answer, not whether the answer is correct.

Each photo has 38 images: the original, the reference release R and 36 releases (9 values of ε × 4 draws). For 200 photos that is 7600 images.

| Task | Model | How agreement is computed |
|---|---|---|
| scene | CLIP ViT-L/14 zero-shot, the 365 classes of Places365 | same top-1 label; top-5 overlap; same indoor/outdoor |
| objects | Grounding DINO base, the 80 COCO classes | box F1 (inside and outside the redrawn regions separately); F1 of the classes present; people-count bin |
| attributes | Qwen2-VL-7B, 6 multiple-choice questions (indoor/outdoor, time of day, weather, season, people, main subject) | same answer |

The exact definitions (prompts, thresholds, resolutions) are in the docstrings of `tasks.py` and `analyze_tasks.py`, fixed before any number was produced.

## How to run

| Command | Device | What it does | Time |
|---|---|---|---|
| `./run.sh` | GPU | The three tasks on all 200 photos, then `analyze_tasks.py` | about 3 hours |
| `./run_references.sh` | GPU | Every utility measure on the two control releases, then `analyze_references.py` | about 40 minutes |
| `<py312> gray_mpl.py` | GPU | mPL of the two control releases | not timed separately |
| `<py312> analyze_tasks.py` | CPU | Recomputes the tables | a few minutes |
| `<py312> plot_all_utility.py`, `plot_utility_table.py` | CPU | Summary figures | a few minutes |

`tasks.py` can be resumed: `<py312> tasks.py scene|objects|attributes [--limit N] [--keys k1,k2]`.

The two Places365 label files are in `D:/GeoBayes_runs/utility_tasks_20261019/places365/`.

## File map

| Script | Output | Content |
|---|---|---|
| `tasks.py` | `RUNS/<task>/<key>.npz` or `.json` | The raw outputs of the three tasks on every image |
| `analyze_tasks.py` | `ANALYSIS_utility_tasks.md`, `utility_tasks_stats.json`, `fig_utility_tasks` | Agreement against ε |
| `references.py make\|sc\|gr` | `RUNS/references/` | Two controls: **gray-out** (the sensitive regions painted gray, i.e. simply removed) and **JPEG 90** (the original recompressed, i.e. almost untouched) |
| `analyze_references.py` | `ANALYSIS_references.md`, `fig_references` | Mechanism A next to the two controls |
| `gray_mpl.py` | `ANALYSIS_gray_mpl.md`, `fig_gray_mpl` | mPL of the two controls |
| `plot_all_utility.py` | `fig_all_utility` | Overview of every utility measure against ε |
| `plot_utility_table.py` | `fig_utility_table` | The summary table drawn as a figure |

## Conclusions

See the Summary table of `ANALYSIS_utility_tasks.md`.

- For most tasks agreement hardly changes between ε = 0.05 and ε = 10; for example scene top-1 is about 26–29% and indoor/outdoor about 85%. The reason is that mechanism A redraws the sensitive regions in full at every ε, and the similarity of the redrawn content to the original does not depend on ε.
- What rises clearly with ε: the location tasks (within 750 km 26.6% → 39.5%, within 2500 km 46.8% → 63.9%) and two attribute questions (people +8.2 percentage points, main subject +9.2).
- Objects inside the redrawn regions are almost all lost (box F1 about 5%); outside the regions about 57% are kept.
