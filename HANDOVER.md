# GeoBayes handover guide

A photo leaks where it was taken. This project answers: **which regions** of a photo leak, **how much** they leak, how much the leakage **drops** once those regions are replaced, and how much **use** the photo keeps.

Leakage is measured with one fixed attacker: **GeoCLIP** (given an image and a set of candidate places, it returns a probability for each place). It stays frozen throughout: never trained, never fine-tuned, never replaced.

## 1 Framework and code

The code follows the framework of the paper, in 5 blocks, one folder per block. Each folder has a README that lists its scripts, inputs, outputs and commands.

| Block | What it does | Folder | Main result |
|---|---|---|---|
| 1. Extract sensitive cues | A fixed vocabulary and SAM 3 cut the photo into regions. GeoCLIP and Shapley values give the location evidence each kind of region contributes. A region whose evidence density is above the photo's average is a sensitive cue | [1_extract_cues](1_extract_cues/README.md) | the cue table `cue_table/` |
| 2. Protect | Every cue gets its own fake place (a decoy) and is redrawn from public photos taken near the decoy. The smaller ε is, the farther the decoy. The same procedure with ε → 0 gives the reference release R | [2_protect](2_protect/README.md) | the releases (on drive D) |
| 3. Measure mPL | GeoCLIP reads the release and the reference R. The difference between the two beliefs is the leakage, mPL | [3_mpl](3_mpl/README.md) | `ANALYSIS_protect_a_loc200.md` |
| 4. Utility | How far the release is from the original, and what it is still good for | [4_utility](4_utility/README.md) | `ANALYSIS_*_content/coarse/...md` |
| 5. Composition | When a photo has several cues, how the total leakage relates to the leakage of each cue | [5_composition](5_composition/README.md) | `ANALYSIS_fit.md`, `ANALYSIS_bayes.md` |
| Shared code | Candidate places, distances, environment switch, GeoCLIP wrapper, plot style | [common](common/README.md) | |

Blocks 1 → 2 → 3 are the backbone and must run in that order. Blocks 4 and 5 read the outputs of blocks 2 and 3.

Current scale: 222 photos entered the pipeline, 200 have sensitive cues (459 cues in total), and each photo has 9 values of ε × 4 draws.

## 2 Getting started in three steps

On the existing machine, open Git Bash at the repository root.

```bash
python check_setup.py        # 1. Health check: read-only, changes nothing. Continue if every line is [ OK ]
./run_mainline.sh tables     # 2. Rebuild every result table and figure from the stored scores. CPU only, about 15 minutes
```

3\. Open `3_mpl/ANALYSIS_protect_a_loc200.md` (the table of mPL against ε) and `3_mpl/fig_a_walk_1…5` (one photo through the whole pipeline). At this point you have reproduced the main result.

## 3 How to run

`run_mainline.sh` is the single entry point of the backbone, with one stage per block. Every stage skips what is already done, so **running the same command again resumes an interrupted run**.

| Command | Block | Device | Time per new photo |
|---|---|---|---|
| `./run_mainline.sh extract` | 1 | GPU | about 4 minutes |
| `./run_mainline.sh protect` | 2 | GPU | about 2 minutes (including the scoring of block 3) |
| `./run_mainline.sh mpl` | 3 | GPU | included in the row above |
| `./run_mainline.sh utility` | 4 | GPU | about 1 minute |
| `./run_mainline.sh tables` | tables and figures of blocks 1, 3 and 4 | CPU | about 15 minutes in total |
| `./run_mainline.sh all` | all of the above, in order | | |

- Progress is written to `D:/GeoBayes_runs/attacker_first_20261011/mainline.log`. When a line says `ERROR`, the full message is in `<step>_mainline.log` next to it.
- The downstream tasks of block 4 and all of block 5 have their own run scripts; see their READMEs.
- The photo list is fixed in `D:/GeoBayes_runs/attacker_first_20261011/plan.json`. Before adding photos, read the header of `1_extract_cues/photos.py`.
- Do not re-render the 222 finished photos. A full rerun takes more than a day of GPU time.

## 4 Main results

**Block 3, mPL against ε** (200 photos; nats per 1000 km; mean over pairs of places, median over photos):

| ε | 0.05 | 0.5 | 1 | 2 | 5 | 10 | unprotected |
|---|---|---|---|---|---|---|---|
| mPL | 0.49 | 1.51 | 1.91 | 2.07 | 2.68 | 2.75 | 4.54 |

All 200 photos leak more at ε = 10 than at ε = 0.05. Most of the rise happens below ε = 2.

**Block 4, utility.** The similarity between the release and the original hardly changes with ε (PSNR about 14 dB), because the sensitive regions are redrawn in full at every ε. Only location-related utility rises clearly with ε.

**Block 5, composition.** When the whole image with all its cues is given to GeoCLIP, the leakage is about that of the strongest single cue. When each cue is read separately and the readings are combined by Bayes' rule, the leakage is about 0.79 × the sum over cues.

**Note: mPL ≤ ε is not a pass criterion.** ε is a parameter of the mechanism; mPL is measured from the attacker's output. Cues are correlated, so a measured mPL above ε is expected.

## 5 Environment

Three Python interpreters are in use. The header of every script says which one it needs.

| Written as | What it is | Used for |
|---|---|---|
| `python x.py` | The system Python, with numpy, scipy, matplotlib and pillow | Statistics and plots on the CPU |
| `<py312> x.py` | The Python 3.12 installed by uv: `~/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe` | Every GPU script and some analysis scripts |
| `cue_extract/.venv/Scripts/python.exe x.py` | The virtual environment of SAM 3 | `segment.py` only |

`<py312>` has no packages of its own. `C.activate(...)` in a script mounts the packages of one virtual environment: `"streetclip"` mounts `cue_extract/.venv` (GeoCLIP, SAM 3) and `"georanker"` mounts `belief_elicit/.venv_gr` (Stable Diffusion, Qwen2-VL). The two names and the two folder names are historical. As a result, **`import numpy` must come after `activate`, and scripts must not be run with `python -I`**.

Reinstalling on another machine (I have not verified this from scratch):

- Package versions of the two environments: `docs/handover/requirements_cue_extract_venv.txt` and `requirements_venv_gr.txt`.
- `uv python install 3.12`; if the path differs from the one above, set the environment variable `GEOBAYES_PY`.
- `pip install diffusers==0.35.2 --target D:/GeoBayes_runs/mpl_eps_expmech/pydeps`
- `pip install lpips==0.1.4 --no-deps --target experiments/image_utility/lpips_pilot/_deps`
- Models are read offline from the local Hugging Face cache; `check_setup.py` prints the list. `facebook/sam3` is gated: request access with your own account.
- The existing results were produced on an RTX 5080 (16 GB). Run only one GPU script at a time.
- When you run a Python script directly instead of through a `.sh` file, run `export PYTHONIOENCODING=utf-8` first. Otherwise printing special characters fails with `UnicodeEncodeError`.

## 6 Data

| Where | What |
|---|---|
| `data/` | The test photos (im2gps3k) with their GPS, the frame sizes, and the 150 fixed candidate places |
| `data/yfcc4k/` (not in git) | The public photo corpus, 4368 photos, used as the reference for redrawing |
| Each block folder | Result tables `ANALYSIS_*.md`, numbers `*_stats.json`, figures `fig_*` |
| `D:/GeoBayes_runs/` (not in git) | Renders, GeoCLIP scores and logs, about 100 GB. Set the environment variable `GEOBAYES_RUNS` to use another location |

The folders on drive D keep the names of the original experiments: `attacker_first_20261011` (blocks 1, 2, 3 and part of 4), `utility_tasks_20261019` (the downstream tasks of block 4) and `cue_composition_20261021` (block 5).

To move to another machine, also copy: the three folders on drive D above, plus `cue_scale_pilot_20261005/plan.json` and `render/*/original.png`, `gps_control_pilot_20261004/emb.npz` and `mpl_eps_expmech/pydeps`; `data/yfcc4k/`; the 26 photos in `data/sample_images/` that are not in git; the model cache; and the two virtual environments. The `path` field in `plan.json` is an absolute path. Analysis of the existing results is not affected, but the paths must be updated before adding photos.

**Data rules:** reports and figures must not show addresses, coordinates, Flickr author names or photo thumbnails. Do not send photos or GPS to external services (for example online APIs). `data/yfcc4k/` is never committed to git.

## 7 Terms

| Term | Meaning |
|---|---|
| Candidate set | 215 places per photo: the true place + 8 points at each of 8 radii around it (1–3000 km) + 150 fixed places worldwide |
| Belief q | The probability over the candidate set, `softmax(GeoCLIP score / 1.33)` |
| Reference release R | The photo with its sensitive regions redrawn from "globally average content", which corresponds to ε → 0. The baseline of the belief |
| mPL | First the evidence of each place, `F(c) = log q_release(c) − log q_R(c)`; then `|F(a) − F(b)| / distance` over pairs of places |
| ε | The privacy parameter of the mechanism; smaller means stronger protection. The decoy density is ∝ exp(−ε·distance/2) |
| mechanism A, loc200 | The name of the current protection mechanism in the code; loc200 is the filtered public corpus (the 1482 photos GeoCLIP locates within 200 km) |
| Player, coalition | Shapley terms: a player is one kind of region; a coalition says which players are kept and which are erased |
| key | The short id of a photo. Every per-photo file is named after it |

## 8 Coding conventions

- There is one attacker and it is frozen. mPL is read from its output, not computed by plugging the mechanism's formula in.
- Definitions come before numbers: an analysis script states what it computes and how it aggregates at the top, and only then is it run.
- A new experiment goes in a new folder, with its large files in `D:/GeoBayes_runs/<same name>/`. Copy the three opening lines of an existing script (`HERE`, `sys.path.insert`, `import repo_paths`) and you can import modules from any block.
- Render and scoring scripts can be resumed. Before extending the photo list, back up the result tables and `cue_table/`.

## 9 Open items

1. The numbers in the paper are still those of the 92-photo version; the current results are for 200 photos.
2. Whether the Bayesian reading of block 5 enters the main line of the paper has not been decided.
3. Utility hardly changes with ε (see section 4). This problem is not solved.
4. Sensitive cues are currently at category level (for example "all buildings") and have not been split further.

The paper and the slides are not in this repository; ask the project owner for them.
