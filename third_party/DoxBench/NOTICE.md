# DoxBench attribution

Upstream: https://github.com/SaFo-Lab/DoxBench
Pinned source: b716724874b4ebb741670883a6ddd8d60ab24651
Authors: SaFo-Lab / DoxBench contributors; see upstream paper and repository.
License: Apache-2.0, full text in LICENSE.

cue_extract/geominer.py adapts the Detector and Analyzer prompts and staged workflow
from code/experiment/experiment.py. Changes: JSON-only transport, existing GeoBayes
client/cache, strict stage validation, all-stage provenance, additional spatial
adapter, explicit unresolved clues and no silent fallback to vanilla prediction.

cue_extract/geominer_taxonomy.py adapts category-memory instructions and the
add/merge/revise workflow from code/experiment/clueminer.py. Changes: small explicit
CLI, validation and new snapshots; no interactive rounds, UI or benchmark runner.

These adapters are not an exact reproduction of the paper's reported results.
Please cite Doxing via the Lens: Revealing Location-related Privacy Leakage on
Multi-modal Large Reasoning Models (ICLR 2026) when describing the reused method.
