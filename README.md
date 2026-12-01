# GeoBayes: which parts of a photo leak its location, and what protection buys

**New here? Read [HANDOVER.md](HANDOVER.md) first (in Chinese).** It covers the environment, where the data lives, how to rerun every result, a glossary and the open items.

## The main line

A photo leaks where it was taken. Leakage is measured with one frozen attacker, **GeoCLIP**: its belief over 215 candidate places per photo, and how far a released photo moves that belief (mPL, nats per 1000 km).

| Step | What happens | Tools |
|---|---|---|
| 1. Segment | One fixed 100-word vocabulary + SAM 3 cut the whole photo into regions | SAM 3 |
| 2. Select | Exact Shapley over region groups says which regions the attacker uses: the sensitive regions (cue table) | SD 1.5 inpainting, GeoCLIP |
| 3. Protect and measure | Each sensitive region gets its own decoy place and is redrawn from public photos near it (mechanism A, corpus loc200). mPL and utility are measured against the privacy parameter eps | SD 1.5 + IP-Adapter, GeoCLIP |

Current scale: 222 photos processed, 200 with sensitive regions (459 regions), 9 eps x 4 draws each.

## Where things are

| Path | Role |
|---|---|
| [experiments/attacker_first_20261011](experiments/attacker_first_20261011/README.md) | The main line, steps 1 to 3. Entry point `run_mainline.sh` |
| [experiments/utility_tasks_20261019](experiments/utility_tasks_20261019/README.md) | Downstream-task utility of the releases |
| [experiments/cue_composition_20261021](experiments/cue_composition_20261021/README.md) | How leakage composes over several cues |
| [experiments/README.md](experiments/README.md) | Index of all 25 experiment folders with their status |
| `scripts/check_setup.py` | Read-only check of the environment, the data and how far each stage has run |
| `paper/overleaf_20261013_revised/` | The manuscript |
| `D:/GeoBayes_runs/<experiment>/` | Renders, scores and logs (not in the repository; set `GEOBAYES_RUNS` to move it) |

## Quick start

From Git Bash at the repository root:

```bash
python scripts/check_setup.py
cd experiments/attacker_first_20261011
./run_mainline.sh analyze
./run_mainline.sh figures
```

The first command changes nothing. The other two rebuild the result tables and figures of the main line from the stored GeoCLIP scores, on the CPU.

## Older material

`belief_elicit/`, `cue_extract/`, `experiments/pixel_laplace_pilot/` and the September documents under `docs/research/` describe the previous approach (GPT-4o cue descriptions, GeoRanker attacker, pixel-level Laplace noise). They are kept because the main line still uses their virtual environments and a few helpers. They do not describe the current method.

## Data rules

DoxBench and im2gps images, coordinates and addresses stay on this machine. Reports and figures carry no addresses, coordinates, photo thumbnails or Flickr author names.
