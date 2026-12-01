# Image utility: default draw 0

This CPU-only analysis measures visual fidelity of existing all-cue pixel
obfuscation outputs. It does not regenerate noise or call an attacker.

## Default repetition policy

- The primary result uses `draw_index = 0`, matching the already completed
  single-draw exponential, GeoCLIP and StreetCLIP experiments.
- Draws 1 and 2 are reserved replications. Do not combine their observations
  with the primary result or average them into a nominal single-draw figure.
- `seed0` is an experiment name for the first saved draw. It does not mean
  every historical image used an integer RNG seed of zero. Preserve each
  image's stored RNG provenance and exact pixels.
- Across attackers, compare the same saved image files and verify hashes.
  Across the two mechanisms, exponential inverse-CDF sampling uses uniforms
  transformed from the same saved Laplace draw. The output noise distributions
  and pixels differ as intended.
- A bootstrap RNG seed is for statistical resampling of images only. It is
  not another privacy-noise draw.

## Current scope

All 200 effective im2gps images, original plus both mechanisms' limit and
epsilon 2,4,6,8,10 views: 2,600 unique input versions. Utility is evaluated
once per saved version and reused for its cached GeoRanker, GeoCLIP and
StreetCLIP measurements. YFCC seed provenance is audited separately but its
utility is not part of this first report.

## Measures and references

Compare native saved RGB pixels to the corresponding exact original.
Normalize RGB by 255. Report mean squared error over all image channels and
over channels inside the all-cue union mask. Exteriors must be exactly equal.
Verify `MSE_full = mask_fraction * MSE_mask` on every image.

SSIM uses an 11-pixel Gaussian window (sigma 1.5), population covariance,
data range 1, and average over RGB channels. Aggregate the full spatial map
over valid centers excluding a 5-pixel exterior border; region SSIM uses
mask centers intersected with that valid interior. Windows can cross mask
boundaries. This is not a crop-only SSIM or a black-background comparison.

Utility always references the original image. mPL references are separately
labelled: both mechanisms against the saved Laplace clipping limit, and both
against the uniform RGB limit as a sensitivity check. Different reference
images cannot be mixed in one mechanism ranking. Self-reference zero limit
points are excluded from the main trade-off curves.

The 95% paired image-bootstrap intervals use 3,000 image resamples, carrying
all conditions and models of each selected image together. They are
conditional on the observed draw 0 and do not establish seed robustness.

## Run

Use the local CPU Python environment. The compute script resolves its isolated
dependencies without changing model environments. Run the three illustrative
cases before the full cohort; see `compute.py --help` for pilot arguments.

The recorded run used scikit-image 0.26.0 and lazy-loader 0.5 installed into
`experiments/image_utility/_deps`, with NumPy 2.4.2, SciPy 1.17.1 and Pillow
12.1.1 from the existing CPU environment. `_deps` is ignored by Git. Install
the two isolated packages with:

    python -m pip install --target experiments/image_utility/_deps --no-deps scikit-image==0.26.0 lazy-loader==0.5

    python experiments/image_utility/compute.py
    python experiments/image_utility/report.py

Outputs: `output/reports/image_utility_seed0_20260917/`. Source experiments
are read-only. `seed_audit.json`, manifests, source hashes and the verification
record make matching and the default-draw choice inspectable.

## Presentation figures

For the clearer four-figure presentation, run:

    python experiments/image_utility/presentation.py

This reads the verified summaries without changing the measurements or v1
figures. Outputs go to `visuals_v2/` under the report directory: a Laplace
mainline figure, four-panel quality comparison, privacy-quality comparison,
and three illustrative image rows. PNGs, individual vector PDFs, a combined
four-page PDF, supplementary uncertainty plots, and a data package are saved.
Main trade-off panels show means; full marginal confidence intervals remain
in `supplementary/`. SSIM axis zooms and off-axis original scores are explicit.
