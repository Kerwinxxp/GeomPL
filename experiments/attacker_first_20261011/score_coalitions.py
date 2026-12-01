"""Step 2c: GeoCLIP scores of the original photo and of every coalition render, against the photo's own
multiscale candidate set (true location, 8 rings x 8 bearings at 1-3000 km, 150 anchors; cue-scale common.py).
Writes RUNS/scores/<key>.npz: files, scores (n_files, n_candidates), gps, kind.  Raw logits; tau is applied later.

  <uv python 3.12> score_coalitions.py [key ...]
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cue_scale_pilot_20261005"))
import common as C  # noqa: E402

C.activate("streetclip")
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from players import coalitions, load_players  # noqa: E402
from segment import RUNS, original, photos  # noqa: E402

sys.path.insert(0, str(C.ROOT / "experiments/attacker_geoclip"))
from adapter import GeoClipScorer  # noqa: E402


def main(keys):
    plan = [p for p in photos() if not keys or p["key"] in keys]
    geo = GeoClipScorer([{"gps": [0.0, 0.0]}])
    (RUNS / "scores").mkdir(exist_ok=True)
    for p in plan:
        dst = RUNS / "scores" / f"{p['key']}.npz"
        n = len(load_players(p["key"])[1])
        files = [("original.png", original(p["key"]))]
        files += [(f"g{z}__inp_s{s}.png", RUNS / "render" / p["key"] / f"g{z}__inp_s{s}.png")
                  for z in coalitions(n) for s in range(4)]
        if dst.exists() or not all(f.exists() for _, f in files):
            continue
        gps, kind = C.candidates(*p["gps"])
        with torch.no_grad():
            g = torch.tensor(np.asarray(gps, np.float32), device="cuda")
            geo.gps_features = torch.nn.functional.normalize(geo.location(g), dim=1)
        t0 = time.time()
        rows = [geo.score([Image.open(f).convert("RGB")])[0] for _, f in files]
        np.savez(dst, files=np.array([n for n, _ in files]), scores=np.array(rows, float), gps=gps, kind=np.array(kind))
        print("scored", p["key"], len(files), "images", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
