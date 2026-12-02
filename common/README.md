# Shared code

Code used by every block. It normally does not need to change.

| File | Content |
|---|---|
| `repo_paths.py` | Puts `common/` and every block folder on `sys.path`, so any script can import modules from any block. Every script starts with `import repo_paths` |
| `common.py` | The 215 candidate places, distances, `logsoftmax`, and the environment switch `activate`. Almost every script does `import common as C` |
| `runtime.py` | The implementation of `activate`: mounts the packages of one virtual environment into Python 3.12 |
| `adapter.py` | Offline GeoCLIP inference (`GeoClipScorer`) |
| `evidence.py` | Basic computations of evidence fields and scale profiles, used by `shapley_groups.py` in block 1 |
| `render.py`, `descriptors.json` | Helper functions for SD 1.5 redrawing (`work_size`, `protected_region`) |
| `sam3_seg.py`, `imaging.py` | The SAM 3 call wrapper; the rule for image resize dimensions |
| `plotstyle.py` | Plot style |

## Writing a new script

Copy these opening lines. After them you can `import` modules from any block (module names are unique across the repository):

```python
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401
import common as C  # noqa: E402

C.activate("streetclip")   # GPU scripts only; "georanker" is the Stable Diffusion environment
import numpy as np  # noqa: E402   must come after activate
```

Reading interfaces you will use most:

| You want | Write |
|---|---|
| The photo list, the path of an original, the run-data folder | `from segment import photos, original, RUNS` |
| The photos with sensitive cues, the mask of the cues | `from cue_table import load_table, sensitive_mask` |
| The candidate places and their pairwise distances | `C.candidates(lat, lon)`, `C.pairwise_km(points)` |
| GeoCLIP scores | `from adapter import GeoClipScorer` |

Apart from the functions listed above, the code in `evidence.py` and `render.py` is left over from earlier experiments and is not used by the main line.
