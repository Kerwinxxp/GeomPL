# GeoBayes: cue-level location leakage and RGB protection

The current mainline is **image → GPT-4o cue descriptions → SAM 3 region masks → frozen GeoRanker beliefs → mPL → direct RGB Laplace perturbation → leakage curves, budget exceedance, and Shapley attribution**.

We study how visual evidence changes an attacker's location belief and whether perturbing that evidence reduces its measured leakage. Accuracy is not the main outcome. The end-to-end pilot is complete; larger attribution studies and broader generalization remain future work.

## Start here

- [Mainline explanation and definitions](docs/research/PROJECT_MAINLINE_AND_NEXT_STEPS.md)
- [Current RGB experiment entry points](experiments/pixel_laplace_pilot/MAINLINE.md)
- [Cue extraction and SAM masks](cue_extract/README.md)
- [GeoRanker and measurement library](belief_elicit/README.md)
- [Current manuscript](paper/overleaf_upload/main.pdf) and [LaTeX source](paper/overleaf_upload/main.tex)
- [Cleanup report and recovery](docs/research/CLEANUP_20260915.md)

## Active structure

| Path | Role |
|---|---|
| `cue_extract/` | Candidate cues, SAM 3 masks, mask readers and visualization |
| `belief_elicit/` | Frozen attacker, geographic geometry, mean/max mPL, Shapley and retained measurement controls |
| `experiments/pixel_laplace_pilot/` | RGB noise, saved images, posteriors, joint and single-cue/coalition experiments |
| `paper/` | Current manuscript and figure builders; historical plotting utilities are not all current paper inputs |
| `output/reports/` | RGB, budget and meeting reports |
| `data/` | Original images, galleries and retained YFCC4K/DoxBench assets |
| `experiments/yfcc4k_v1/`, `experiments/doxbench_*` | Retained dataset tools; not part of the current 50-image cohort |
| `archive/exploration_20260915/` | Local recovery package for secondary exploration, excluded from normal Git/search discovery |

`experiments/latent_laplace_demo/` now contains conservatively retained **frozen support and provenance dependencies**. RGB scoring still imports historical helpers there and verifies historical source hashes. Those paths stay unchanged; latent generation is not an active experiment. See that folder's `README.md`.

## Measurement convention

For a fixed image, mask union and noise draw, use the corresponding **exact clipped-noise limit image** as reference. Finite-noise images and the original are scored against this same reference. This is an operational attacker reference, not a uniform city distribution.

mPL is the absolute change in pairwise log odds divided by geographic distance in units of 1,000 km. Report the mean across pairs and the maximum separately. The gallery has 138 labels; probability aggregation at the 2 km alias merge yields 137 locations and 9,316 unordered pairs.

```text
Z ~ Laplace(0, 1) independently per pixel/channel
I_epsilon[M] = round(255 * clip(I[M]/255 + Z/epsilon, 0, 1))
I_epsilon[~M] = I[~M]
reference[M] = 255 * (Z > 0)
```

Smaller epsilon means stronger noise. Keep **mechanism epsilon**, **measured mPL**, and **target budget B** distinct. Fixed-mask pixel-L1 metric DP does not establish a city-mPL bound by the same epsilon. Shared saved draws are experimental pairing devices.

For Shapley at fixed epsilon, the union of selected cue masks receives finite-noise pixels; protected pixels outside that union stay at the same noise limit. All subsets share one reference. Signed Shapley allocations sum to the joint game value; standalone cue effects need not be additive.

## Completed evidence

- Joint: 50 images × 3 draws × epsilon {2,4,6,8,10}; 950 unique posterior entries, including originals and references.
- At epsilon 2, image-average mean-pair mPL is below the original in 49/50 images; maximum-pair mPL is lower in 45/50. Cohort means rise with epsilon; individual curves are not universally monotone.
- Budget analysis: B = 0.1–0.5. Threshold each image/draw measurement before aggregation; report mean-pair and maximum-pair violations separately.
- Exact attribution: one statue image, four cues, all 16 subsets, five epsilon levels, three draws. This is not a 50-image Shapley study.

Default visual examples begin with the New York equestrian statue; example order does not change cohort selection.

## Lightweight checks

From the repository root:

```powershell
python experiments/pixel_laplace_pilot/test_noise.py
python experiments/pixel_laplace_pilot/measure_fifty_image.py --help
python scripts/check_mainline_cleanup.py
```

The last command validates cleanup and cached numerical results without inference. Scoring uses the established runtime recorded in each completed run. See the experiment guide before launching anything.
