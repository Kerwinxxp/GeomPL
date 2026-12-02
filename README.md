# GeoBayes: which parts of a photo leak its location, and what protection buys

**New here? Read [HANDOVER.md](HANDOVER.md) (in Chinese).** It covers the framework, how to rerun every result, the environment, where the data lives and the open items.

Leakage is measured with one frozen attacker, **GeoCLIP**: its belief over 215 candidate places per photo, and how far a released photo moves that belief (mPL, nats per 1000 km).

## The framework, one folder per block

| Block | What happens | Folder |
|---|---|---|
| 1. Extract sensitive cues | A fixed vocabulary and SAM 3 cut the photo into regions; exact Shapley over region groups says which regions the attacker uses | [1_extract_cues](1_extract_cues/README.md) |
| 2. Protect | Every cue gets its own decoy place and is redrawn from public photos near it; the same redraw with eps -> 0 is the reference release R | [2_protect](2_protect/README.md) |
| 3. Measure mPL | GeoCLIP reads the release and R; the shift between the two beliefs is the leakage | [3_mpl](3_mpl/README.md) |
| 4. Utility | How far the release is from the original, and what it is still good for | [4_utility](4_utility/README.md) |
| 5. Composition | How the leakage of several cues combines | [5_composition](5_composition/README.md) |
| Shared code | Candidate places, distances, environments, GeoCLIP wrapper | [common](common/README.md) |

Current scale: 222 photos processed, 200 with sensitive cues (459 cues), 9 eps x 4 draws each.

## Quick start

From Git Bash at the repository root:

```bash
python check_setup.py
./run_mainline.sh tables
```

The first command changes nothing. The second rebuilds every result table and figure from the stored GeoCLIP scores, on the CPU, in about 15 minutes. The main result is `3_mpl/ANALYSIS_protect_a_loc200.md`.

Renders, scores and logs live outside the repository in `D:/GeoBayes_runs/` (set `GEOBAYES_RUNS` to move it).
