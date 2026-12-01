"""Score images against their own multiscale candidate set.

  python score.py --model georanker|geoclip --set pilot|calib|part|gap|gap2

GeoRanker uses the GPS-only prompt (variant A: "How far is this place from latitude: .., longitude: ..?"),
since ring points have no place name; GeoCLIP scores coordinates natively.  Raw scores (rewards /
logits) are stored; temperatures are fitted later on the calibration set.
Writes RUNS/scores/<model>_<set>/<key>.npz with files, scores (n_files, n_candidates), gps, kind.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def items(which):
    if which == "calib":
        for c in json.loads((C.RUNS / "calib.json").read_text(encoding="utf-8")):
            yield c["key"], c["gps"], [("original.png", Path(c["path"]))]
    else:
        for p in json.loads((C.RUNS / "plan.json").read_text(encoding="utf-8")):
            d = C.RUNS / {"part": "render_part", "gap": "render_gap", "gap2": "render_gap2"}.get(which, "render") / p["key"]
            yield p["key"], p["gps"], [(f.name, f) for f in sorted(d.glob("*.png"))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["georanker", "geoclip"])
    ap.add_argument("--set", required=True, choices=["pilot", "calib", "part", "gap", "gap2"])
    a = ap.parse_args()
    C.activate("georanker" if a.model == "georanker" else "streetclip")
    import numpy as np
    from PIL import Image
    out = C.RUNS / "scores" / f"{a.model}_{a.set}"
    out.mkdir(parents=True, exist_ok=True)
    if a.model == "georanker":
        from georanker_fast import score_rewards_fast

        def score(img, gps):
            return score_rewards_fast(img, [[float(x), float(y)] for x, y in gps], [None] * len(gps))
    else:
        import torch
        sys.path.insert(0, str(C.ROOT / "experiments/attacker_geoclip"))
        from adapter import GeoClipScorer
        geo = GeoClipScorer([{"gps": [0.0, 0.0]}])

        def score(img, gps):
            g = torch.tensor(np.asarray(gps, np.float32), device="cuda")
            with torch.no_grad():
                geo.gps_features = torch.nn.functional.normalize(geo.location(g), dim=1)
            return geo.score([img])[0]
    for key, true_gps, files in items(a.set):
        dst = out / f"{key}.npz"
        names = [n for n, _ in files]
        if dst.exists() and list(np.load(dst)["files"]) == names:
            continue
        gps, kind = C.candidates(*true_gps)
        t0 = time.time()
        rows = [score(Image.open(f).convert("RGB"), gps) for _, f in files]
        np.savez(dst, files=np.array(names), scores=np.array(rows, float), gps=gps, kind=np.array(kind))
        print(a.model, a.set, key, len(files), "images", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
