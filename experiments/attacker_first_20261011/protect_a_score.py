"""Step 3b (mechanism A): GeoCLIP scores of the original photo, the reference and every release of
protect_a_render.py over the photo's candidate set (the same set as step 2 and protect_score.py).
Writes RUNS/protect_a_scores/<key>.npz: files, scores (n_files, n_candidates), gps, kind.
With --corpus loc200 it reads RUNS/protect_a_loc200 and writes RUNS/protect_a_loc200_scores (see protect_a_render.py).

  <uv python 3.12> protect_a_score.py [--corpus loc200] [key ...]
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


def main(keys, folder="protect_a"):
    table = [p for p in load_table() if (RUNS / folder / p["key"] / "meta.json").exists() and (not keys or p["key"] in keys)]
    geo = GeoClipScorer([{"gps": [0.0, 0.0]}])
    (RUNS / f"{folder}_scores").mkdir(exist_ok=True)
    for p in table:
        src, dst = RUNS / folder / p["key"], RUNS / f"{folder}_scores" / f"{p['key']}.npz"
        if dst.exists():
            continue
        meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
        files = [("original.png", original(p["key"])), ("base.png", src / "base.png"), ("ref.png", src / "ref.png")]
        files += [(n, src / n) for n in meta["releases"]]
        gps, kind = C.candidates(*p["gps"])
        with torch.no_grad():
            g = torch.tensor(np.asarray(gps, np.float32), device="cuda")
            geo.gps_features = torch.nn.functional.normalize(geo.location(g), dim=1)
        rows = [geo.score([Image.open(f).convert("RGB")])[0] for _, f in files]
        np.savez(dst, files=np.array([n for n, _ in files]), scores=np.array(rows, float), gps=gps, kind=np.array(kind))
        print("scored", p["key"], len(files), "images", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    variant = args.pop(args.index("--corpus") + 1) if "--corpus" in args else "all"
    main([a for a in args if a != "--corpus"], "protect_a" if variant == "all" else f"protect_a_{variant}")
