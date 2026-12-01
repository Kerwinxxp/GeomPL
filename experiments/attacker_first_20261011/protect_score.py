"""Step 3b: GeoCLIP scores of the original photo, the erase renders and every release (protect_render.py),
over the photo's candidate set.  Writes RUNS/protect_scores/<key>.npz: files, scores (n_files, n_candidates),
gps, kind, release (the file of each candidate's release).

  <uv python 3.12> protect_score.py [key ...]
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cue_scale_pilot_20261005"))
import common as C  # noqa: E402

C.activate("streetclip")
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from cue_table import load_table  # noqa: E402
from segment import RUNS, original  # noqa: E402

sys.path.insert(0, str(C.ROOT / "experiments/attacker_geoclip"))
from adapter import GeoClipScorer  # noqa: E402


def main(keys):
    table = [p for p in load_table() if not keys or p["key"] in keys]
    geo = GeoClipScorer([{"gps": [0.0, 0.0]}])
    (RUNS / "protect_scores").mkdir(exist_ok=True)
    for p in table:
        src, dst = RUNS / "protect" / p["key"], RUNS / "protect_scores" / f"{p['key']}.npz"
        if dst.exists() or not (src / "map.json").exists():
            continue
        release = json.loads((src / "map.json").read_text(encoding="utf-8"))["files"]
        files = [("original.png", original(p["key"]))]
        files += [(n, src / n) for n in ["erase_s21.png", "erase_s22.png"] + sorted(set(release))]
        gps, kind = C.candidates(*p["gps"])
        with torch.no_grad():
            g = torch.tensor(np.asarray(gps, np.float32), device="cuda")
            geo.gps_features = torch.nn.functional.normalize(geo.location(g), dim=1)
        rows = [geo.score([Image.open(f).convert("RGB")])[0] for _, f in files]
        np.savez(dst, files=np.array([n for n, _ in files]), scores=np.array(rows, float), gps=gps, kind=np.array(kind),
                 release=np.array(release))
        print("scored", p["key"], len(files), "images", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
