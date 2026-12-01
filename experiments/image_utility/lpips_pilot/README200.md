# Full 200-image LPIPS experiment

This extends the verified 10-image pilot to the fixed local im2gps3k cohort.
The experiment uses the first saved draw (`draw_index = 0`), both pixel-noise
mechanisms, and epsilon values 2, 4, 6, 8, and 10. It measures 2,000 noisy images
and 200 original self-comparisons. It does not generate new noise or rerun an attacker.

## Measurement

- Standard scalar LPIPS, AlexNet v0.1, pretrained backbone and learned weights.
- Exact original image as the utility reference; full native-resolution RGB.
- Float32 input in [0, 1], with official `normalize=True`; no resizing or cropping.
- MSE and SSIM are reused from the frozen draw-0 utility measurements.
- The original image, protected mask, and noisy image are checked by SHA256.
- Whole-image scores are aggregated with equal weight per image.
- LPIPS is a perceptual distance: lower is better. It is not bounded by 1.

## Reproduce in this workspace

Run these commands from the GeoBayes repository root. LPIPS dependencies are
isolated in this directory's `_deps`; the pretrained weights are pinned by hash.

```powershell
C:/Users/phdwf/miniconda3/envs/Textreinden/python.exe experiments/image_utility/lpips_pilot/compute.py --cohort full200 --device cuda
C:/Users/phdwf/miniconda3/python.exe experiments/image_utility/lpips_pilot/verify200.py
C:/Users/phdwf/miniconda3/python.exe experiments/image_utility/lpips_pilot/report200.py
C:/Users/phdwf/miniconda3/python.exe experiments/image_utility/lpips_pilot/tradeoff200.py
```

The default output is `output/reports/image_utility_lpips200_draw0_20260917/`.
The historical 10-image outputs remain in their separate directory. Source
images are required at the paths recorded in `selected_inputs.json`.

## Files

- `lpips_metrics.jsonl` and `.csv`: per-image raw results, preserved MSE/SSIM,
  file identities, and added LPIPS scores.
- `summary.csv`: mean, median, spread, and quantiles for each condition.
- `lpips_monotonicity.csv`: all 400 image/mechanism trajectories.
- `paired_differences.csv`: paired differences between mechanisms.
- `verification.json`: completeness, reference identities, layer sums, and
  exact agreement with the overlapping 10-image pilot.
- `input_audit.json`, `selected_inputs.json`, and `run_info.json`: provenance.
- `REPORT.md` and PNG/PDF figures: summary and visualizations.
- `lpips_mpl_joined.csv`, `tradeoff_summary.json`, and `TRADEOFF.md`: exact
  pairing with existing GeoRanker scores under two shared reference conventions.

Draw 0 denotes each image's existing first saved realization; it does not mean
every image has a literal numeric seed of zero. These results cover one draw.
An equal numeric epsilon does not imply equal measured city-level privacy.
