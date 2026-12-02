# Block 4: Utility

**Input:** the releases (block 2). **Output:** how far the releases are from the originals and what they are still good for.

Two parts: image-level measures in this folder, and downstream tasks in `downstream_tasks/`.

## Image-level measures (this folder)

Run: `./run_mainline.sh utility` (measurement on the GPU), then `./run_mainline.sh tables` (tables on the CPU). `RUNS/` = `D:/GeoBayes_runs/attacker_first_20261011/`.

| What is measured | Measurement script (uv Python 3.12) | Table script (system python) | Result |
|---|---|---|---|
| PSNR and LPIPS (whole image and redrawn regions) | `protect_a_content_cost.py` | `protect_a_content_analyze.py` | `ANALYSIS_protect_a_loc200_content.md` |
| Agreement of the Qwen2-VL caption with the caption of the original (BERTScore, ROUGE-L) | `protect_a_captions.py` | same | same |
| Share of releases whose GeoCLIP top-1 falls within 1 / 25 / 200 / 750 / 2500 km | `protect_a_coarse_utility.py` | `protect_a_coarse_analyze.py` | `ANALYSIS_protect_a_loc200_coarse.md` |
| CLIP ViT-H similarity to the original | `protect_a_utility.py` | `protect_a_utility_analyze.py` | `ANALYSIS_protect_a_loc200_utility.md` |
| Distance between the decoy and the true place | (no measurement needed) | `protect_a_geo_utility.py` | `ANALYSIS_protect_a_loc200_geo_utility.md` |

The measurements are stored in `RUNS/protect_a_loc200_{content,captions,coarse,utility}/`.

## Downstream tasks (`downstream_tasks/`)

When someone uses a release to recognise the scene, detect objects or answer attribute questions, are the answers the same as on the original? See [downstream_tasks/README.md](downstream_tasks/README.md).

## Conclusions

- Image-level similarity hardly changes with ε (PSNR about 14 dB), because the sensitive regions are redrawn in full at every ε.
- What rises clearly with ε is location-related utility (for example whether the country or continent can still be recognised).
- **This is the open problem of the project:** the strength of protection changes, but how much of the photo's content is kept does not change with it.
