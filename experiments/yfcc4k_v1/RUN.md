# YFCC4k retained measurement workflow

The active scope is image → extracted cue masks → GeoRanker posterior for the original and masked images → mPL → exact Shapley attribution. Protection experiments and category aggregation are archived.

## Inputs and metric

Keep `data/yfcc4k/` intact, including the 20/100/200-image manifests, `gallery_yfcc.json`, `results_sam3/`, sweep/lattice JSON files, and `location_prior_yfcc.json`. The gallery has 179 candidate labels. Existing scoring uses `--merge-km 2.0`; the cached mPL is the **city-pair mean** implemented by `belief_elicit.geometry.mpl`. The separate maximum implementation in `risk.py` does not redefine these existing values. A masked-image posterior serves as the reference in the recorded cue-removal game; it is not automatically a Bayesian content-free prior or a privacy guarantee.

Shapley uses the saved subset-game values and dedup mappings. A partial lattice supports attribution only for complete per-image games. Check completeness rather than treating a 100-image manifest as 100 completed results.

## Cached CPU analysis

From the repository root, in a Command Prompt with a Python environment containing NumPy, Pillow and Matplotlib:

```bat
set PY=python
experiments\yfcc4k_v1\RUN_POST_LATTICE.cmd
```

The runner checks the lattice, deduplicates cue masks, computes Shapley/SII and draws overview/case figures. It performs no new extraction or GeoRanker scoring. `--inpaint none --inpaint-controls none --controls none` prevents loading the original dataset's unrelated control arms. A failed core analysis step returns a nonzero status; incomplete images are reported and skipped.

Defaults read the 20-image pilot and write to `results/`, `figures/` and `logs/`. To analyze the 100-image cache without overwriting the pilot:

```bat
set SWEEP=data\yfcc4k\sweep_yfcc100.json
set LATTICE=data\yfcc4k\lattice_yfcc100.json
set SRC=data\yfcc4k\subset_yfcc100.jsonl
set OUT=experiments\yfcc4k_v1\results100_recheck
set FIG=experiments\yfcc4k_v1\figures100_recheck
set LOG=experiments\yfcc4k_v1\logs100_recheck
experiments\yfcc4k_v1\RUN_POST_LATTICE.cmd
```

The runner retains its historical `*_yfcc20` output filenames even with overridden inputs. Existing `results100_partial/*_yfcc100.json` files remain preserved historical artifacts.

## Scoring entry points

`RUN_100.cmd` retains the 100-image extraction/sweep/lattice launch sequence and resumes from cached outputs. Running it can invoke the extraction API and GPU; it is not the cached CPU analysis command. Inspect its interpreter settings before use.

The individual entry points are `cue_extract.run_extract_sam3`, `belief_elicit.run_georanker_sweep` and `belief_elicit.run_georanker_lattice`. Pass this dataset's manifest, cue directory, gallery and separate output paths explicitly; preserve `--merge-km 2.0` when extending the existing run. The sweep and lattice commands accept `--dry-run` for a workload/provenance check without scoring.

The next scientific decision is the definition of the mPL game and the desired maximum-based statistic. This cleanup preserves prior numerical results without silently changing that definition.
