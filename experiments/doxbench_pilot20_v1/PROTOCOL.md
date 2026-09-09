# DoxBench retained measurement protocol

The retained pipeline is cue extraction → original/per-cue masked posteriors → subset lattice → cue-mask deduplication → exact Shapley/SII attribution. The DoxBench run remains paused; retaining its data and scripts does not indicate that every lattice is complete.

## Frozen inputs

Keep `data/doxbench/` and the local ignored measurement artifacts. `subset_dox20.jsonl` is the frozen 20-image sample. Rebuilding it with `make_subset.py` requires `experiments/doxbench_smoke_v1/sample.json`, `dox_common.py` and the source dataset. Keep the gallery, cue records, sweep and lattice together so their probability vectors remain interpretable.

DoxBench contains address-level labels and should not be described as the same city-level gallery used by YFCC. Its historical scoring geometry uses `--merge-km 0.2`. Existing sweep/lattice mPL values use the **city-pair mean** in `belief_elicit.geometry.mpl` (over this gallery's candidate locations). They are not replaced by `risk.py`'s maximum statistic during cleanup. The cue-removal reference distribution and the content-free location prior have different roles and must remain distinguishable.

## Cached analysis

From the repository root, in a Command Prompt with NumPy, Pillow and Matplotlib available:

```bat
set PY=python
experiments\doxbench_pilot20_v1\RUN_POST_LATTICE.cmd
```

This runs `check_lattice.py`, `dedup_cues`, `shapley_v3`, `plot_overview` and `plot_case_study`. It performs no GPU scoring or new extraction. Shapley explicitly disables unrelated inpaint/control inputs. The completeness check warns on partial lattices; attribution uses only complete per-image games. A core command failure produces a nonzero exit code.

Preserve `results/`'s cue dedup mappings and Shapley JSON together with the source sweep/lattice. Generated case images and result records may contain private source imagery or addresses; the existing local ignore rules remain in place. Public reports should not expose those source details.

## Reproduction boundary

The scoring entry points are `belief_elicit.run_georanker_sweep` and `belief_elicit.run_georanker_lattice`, using the DoxBench manifest, cue directory, gallery, `--merge-km 0.2`, and explicit dataset-specific output paths. Both support `--dry-run`. Restarting the paused GPU experiment is a separate decision.

Protection-set selection, category aggregation and other auxiliary experiments are outside this retained protocol and are recoverable from the archive branch.
