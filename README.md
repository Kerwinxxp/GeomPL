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
| [experiments/README.md](experiments/README.md) | What each folder under `experiments/` is for |
| `scripts/check_setup.py` | Read-only check of the environment, the data and how far each stage has run |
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

## What is in this repository

Only the current main line: the three experiment folders above and the few shared modules and data files they import. `cue_extract/`, `belief_elicit/` and three small folders under `experiments/` keep their historical names; they now hold only those shared pieces and the locations of the two virtual environments. Earlier approaches and closed explorations are not part of this repository.

## Data rules

DoxBench and im2gps images, coordinates and addresses stay on this machine. Reports and figures carry no addresses, coordinates, photo thumbnails or Flickr author names.
