"""Cue composition: GeoCLIP scores of the single-cue releases (render_single.py) over the photo's candidate set.

The same frozen attacker and the same candidate set as attacker_first_20261011/protect_a_score.py (C.candidates:
true location, 8 rings x 8 bearings at 1-3000 km, 150 anchors).  Writes RUNS/scores/<key>.npz: files, scores, gps,
kind.  ref.png is scored again as a check against the stored loc200 scores (should be identical).

  <uv python 3.12> score.py [key ...]
"""
import os
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP_A = HERE.parent / "attacker_first_20261011"
sys.path.insert(0, str(EXP_A.parent / "cue_scale_pilot_20261005"))
import common as C  # noqa: E402

C.activate("streetclip")
sys.path.insert(0, str(EXP_A))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from segment import RUNS as RUNS_A  # noqa: E402

sys.path.insert(0, str(C.ROOT / "experiments/attacker_geoclip"))
from adapter import GeoClipScorer  # noqa: E402

RUNS = Path(os.environ.get("GEOBAYES_RUNS", "D:/GeoBayes_runs")) / "cue_composition_20261021"
SRC = RUNS_A / "protect_a_loc200"


def main(keys):
    from render_single import photos
    todo = [p for p in photos((2, 3, 4, 5)) if (RUNS / p["key"] / "meta.json").exists() and (not keys or p["key"] in keys)]
    geo = GeoClipScorer([{"gps": [0.0, 0.0]}])
    (RUNS / "scores").mkdir(exist_ok=True)
    for p in todo:
        key = p["key"]
        dst = RUNS / "scores" / f"{key}.npz"
        if dst.exists():
            continue
        meta = json.loads((RUNS / key / "meta.json").read_text(encoding="utf-8"))
        files = [("ref.png", SRC / key / "ref.png")] + [(n, RUNS / key / n) for n in meta["releases"]]
        gps, kind = C.candidates(*p["gps"])
        stored = np.load(RUNS_A / "protect_a_loc200_scores" / f"{key}.npz")
        assert np.allclose(stored["gps"], gps), key
        with torch.no_grad():
            g = torch.tensor(np.asarray(gps, np.float32), device="cuda")
            geo.gps_features = torch.nn.functional.normalize(geo.location(g), dim=1)
        rows = [geo.score([Image.open(f).convert("RGB")])[0] for _, f in files]
        check = float(np.abs(rows[0] - stored["scores"][list(stored["files"]).index("ref.png")]).max())
        np.savez(dst, files=np.array([n for n, _ in files]), scores=np.array(rows, float), gps=gps, kind=np.array(kind),
                 ref_check_max_abs_diff=check)
        print(f"scored {key} {len(files)} images; ref check max abs diff {check:.2e}", flush=True)
    print("== score done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
