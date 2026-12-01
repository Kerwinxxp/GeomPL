"""Which public photos show where they were taken?  Decided by the attacker itself (user's decision, 2026-10-13).

The redraw of mechanism A stands for a decoy place by the public photos shot around it (protect_a_render.py).  The
corpus (YFCC4k, 4368 geotagged Flickr photos of any subject) is mostly photos that say little about the place.
Rule, fixed before the rerun: a public photo is kept if GeoCLIP, asked where it was taken (its own 100K gallery of
coordinates, top-1), answers within 200 km of the photo's GPS - the region level of the usual geolocation scale
(1 / 25 / 200 / 750 / 2500 km).  The rule looks at the public photo only, never at a test photo or at eps.

Uses the GeoCLIP image embeddings already stored with the corpus.  Writes RUNS/corpus_geoclip_error.npz: ids, err_km.

  <uv python 3.12> corpus_select.py
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cue_scale_pilot_20261005"))
import common as C  # noqa: E402

C.activate("streetclip")
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from segment import RUNS  # noqa: E402

sys.path.insert(0, str(C.ROOT / "experiments/attacker_geoclip"))
from adapter import PACKAGE, GeoClipScorer  # noqa: E402

EMB = Path(os.environ.get("GEOBAYES_RUNS", "D:/GeoBayes_runs")) / "gps_control_pilot_20261004/emb.npz"
LIMIT_KM = 200.0


def main():
    z = np.load(EMB)
    gallery = np.loadtxt(PACKAGE / "model/gps_gallery/coordinates_100K.csv", delimiter=",", skiprows=1)
    geo = GeoClipScorer([{"gps": [0.0, 0.0]}])
    with torch.no_grad():
        loc = torch.cat([torch.nn.functional.normalize(geo.location(torch.tensor(gallery[i:i + 20000], dtype=torch.float32, device="cuda")), dim=1)
                         for i in range(0, len(gallery), 20000)])
        top = (torch.tensor(z["g"], device="cuda") @ loc.T).argmax(1).cpu().numpy()
    err = C.haversine_km(z["gps"], gallery[top])
    np.savez(RUNS / "corpus_geoclip_error.npz", ids=z["ids"], err_km=err)
    for t in (1, 25, 200, 750, 2500):
        print(f"GeoCLIP within {t:>4} km: {int((err <= t).sum()):>5} of {len(err)} ({100 * (err <= t).mean():.0f}%)")
    print("kept at", LIMIT_KM, "km:", int((err <= LIMIT_KM).sum()))


if __name__ == "__main__":
    main()
