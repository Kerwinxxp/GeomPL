# GeoBayes: cue-level mPL and Shapley attribution

The active pipeline is **image → cue extraction and masks → GeoRanker distributions
for the full image and masked cue subsets → mPL → Shapley attribution**.
It measures the attacker's belief shift when visual evidence is removed.

## Current scope

- `cue_extract/`: cue naming, SAM 3 masks and supported GeoMiner frontend.
- `belief_elicit/`: frozen GeoRanker, interventions, geographic geometry,
  sweep/lattice scoring, mask deduplication and Shapley. Existing control/inpainting
  dependencies and baseline results remain available.
- `data/`: original datasets plus local YFCC4K and DoxBench, galleries and cached
  distributions. Dataset assets remain outside Git.
- `experiments/yfcc4k_v1/`, `experiments/doxbench_pilot20_v1/` and
  `experiments/doxbench_smoke_v1/`: dataset preparation and measurement runners.
- `tests/`: library, masking, extraction and execution checks.

Training, extra KL/JS reports, text/pixel protection mechanisms, attribute summaries
and exploratory grounding experiments are archived locally.
See [cleanup and recovery](docs/research/CLEANUP_AND_RECOVERY.md).
Older baseline utilities remain where they support existing measurements; they
are not all part of the active run sequence.

## Measurement convention

Existing `geometry.mpl` results use the **mean over candidate pairs** of the absolute
change in log odds divided by distance, in nats per 1,000 km. For a removed set S,
compare the full-image and masked-S distributions; Shapley attributes this set function.
`risk.mpl_max_vs` implements a separate maximum-pair statistic. Cleanup changes
neither formula nor historical values. The mean is not a maximum or an epsilon guarantee.

The original gallery has 138 labels; YFCC has its own 179-label gallery.
DoxBench has a separate candidate space and must not silently be treated as the
same city-level experiment. Probabilities are empirical GeoRanker outputs.

## Setup and run

Use the existing environments or follow [GeoRanker setup](belief_elicit/README.md)
and [cue extraction](cue_extract/README.md). Cue naming reads `OPENAI_API_KEY`
from the environment. Acquire datasets and model weights separately.

Core commands (use `--help` for dataset path options):

```text
python -m cue_extract.run_extract_sam3 --help
python -m belief_elicit.run_georanker_sweep --help
python -m belief_elicit.run_georanker_lattice --help
python -m belief_elicit.dedup_cues --help
python -m belief_elicit.shapley_v3 --help
```

Use [YFCC instructions](experiments/yfcc4k_v1/RUN.md) or
[the DoxBench protocol](experiments/doxbench_pilot20_v1/PROTOCOL.md).
Post-lattice runners check completeness, deduplicate masks, calculate Shapley and
plot results. Incomplete lattices do not establish exact attribution for every image.

## Research direction

The eventual question remains the relation between **maximum posterior leakage
and a metric-DP mechanism's epsilon**. This baseline stops at cue-level measurement
and Shapley. Before adding protection again, agree on the maximum-pair definition,
the compared distributions, and the link between protected and secret domains.
See [current mainline](docs/research/PROJECT_MAINLINE_AND_NEXT_STEPS.md).
