"""GeoCLIP resolution on the 100 calibration photos: log-odds of the true location against ring
points at each radius, for the right image and for a shuffled image (photo i scored against the
candidate set of photo i+37), which isolates the location prior.  Writes RUNS/resolution.json.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

C.activate("streetclip")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(C.ROOT / "experiments/attacker_geoclip"))
from adapter import GeoClipScorer  # noqa: E402

TAU = 1.33          # fitted on the same calibration set (analyze.fit_tau)


def main():
    geo = GeoClipScorer([{"gps": [0.0, 0.0]}])
    cal = json.loads((C.RUNS / "calib.json").read_text(encoding="utf-8"))
    out = {"radii": C.RADII, "true": [], "shuffled": []}
    for i, c in enumerate(cal):
        img = Image.open(c["path"]).convert("RGB")
        for name, owner in (("true", c), ("shuffled", cal[(i + 37) % len(cal)])):
            gps, kind = C.candidates(*owner["gps"])
            g = torch.tensor(np.asarray(gps, np.float32), device="cuda")
            with torch.no_grad():
                geo.gps_features = torch.nn.functional.normalize(geo.location(g), dim=1)
            s = np.array(geo.score([img])[0]) / TAU
            kind = np.array(kind)
            # per ring: log-odds against each of the 8 points (kept separate for win rates)
            out[name].append([(s[0] - s[kind == f"ring{r}"]).tolist() for r in C.RADII])
    (C.RUNS / "resolution.json").write_text(json.dumps(out), encoding="utf-8")
    print("saved", C.RUNS / "resolution.json")


if __name__ == "__main__":
    main()
