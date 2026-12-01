"""Step 3j (mechanism A): coarse location utility read from the released image (plan A, decided with the user 2026-10-14).

Why: mechanism A trades eps against location only; the content cost of redrawing does not depend on eps
(protect_a_content_analyze.py).  So a downstream task whose utility moves with eps has to use where the photo is from.
The useful one, as in geo-indistinguishability (Andres et al., CCS 2013), is the coarse scale the user is willing to
share (country, continent), while the fine scale (street, city) is what is protected.  Unlike the decoy distance
(protect_a_geo_utility.py), which the mechanism sets, this is read from the released image.
Fixed before any number was computed:

  task         coarse geotagging of the released photo, e.g. a photo platform's country tag or an album sorted by country
  readout      GeoCLIP, the same frozen model as the attacker (no refit), with its own standard prediction: top-1 over
               its 100K-coordinate GPS gallery (as in the GeoCLIP paper and corpus_select.py).  Not the candidate-set
               belief that mPL is read from.
  images       for every photo the original, the reference R (release at eps -> 0) and all 36 releases (9 eps x 4)
  error        haversine km between the prediction and the photo's GPS
  levels       the standard geolocation scale 1 / 25 / 200 / 750 / 2500 km (street / city / region / country / continent)
               utility       accuracy at country (750 km) and continent (2500 km)
               privacy side  accuracy at street (1 km) and city (25 km), same readout, for the scale comparison only;
                             the privacy measure of the paper stays mPL.  Region (200 km): table only.
  accuracy     at a level and eps: share of the 368 releases (92 photos x 4) predicted within the level, i.e. per photo
               the share of its 4 releases, averaged over photos
  uncertainty  95% bootstrap interval over photos (2000 resamples, seed 0, the same resamples for every cell); photos
               are resampled, not releases, since the 4 releases of a photo share its untouched context
  anchors      the original (no protection) and R (eps -> 0)
  paired       photos whose share within 750 / 2500 km is higher / equal / lower at eps 10 than at eps 0.05
  secondary    median error (km) over photos, per photo the median over its 4 releases: table only
  figure       two panels, country and continent: accuracy against eps (one line, bootstrap band), the original and R
               as dashed lines
  expectation  written down before running: utility accuracy between R and the original, rising with eps.  Reported
               as it comes out, also if flat (e.g. if the untouched context already tells the country).

Writes RUNS/<folder>_coarse/<key>.npz: files, pred (n, 2) lat/lon, err_km.  Tables and figure:
protect_a_coarse_analyze.py.

  <uv python 3.12> protect_a_coarse_utility.py [--corpus all]      default: loc200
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
from adapter import PACKAGE, GeoClipScorer  # noqa: E402


def main(folder):
    gallery = np.loadtxt(PACKAGE / "model/gps_gallery/coordinates_100K.csv", delimiter=",", skiprows=1)
    geo = GeoClipScorer([{"gps": [0.0, 0.0]}])
    with torch.no_grad():
        loc = torch.cat([torch.nn.functional.normalize(geo.location(torch.tensor(gallery[i:i + 20000], dtype=torch.float32, device="cuda")), dim=1)
                         for i in range(0, len(gallery), 20000)])
    dst = RUNS / f"{folder}_coarse"
    dst.mkdir(exist_ok=True)
    for p in load_table():
        key, src = p["key"], RUNS / folder / p["key"]
        if not (src / "meta.json").exists() or (dst / f"{key}.npz").exists():
            continue
        meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
        files = [("original.png", original(key)), ("ref.png", src / "ref.png")] + [(n, src / n) for n in meta["releases"]]
        with torch.no_grad():
            top = [int((geo._image_features(geo.pixels([Image.open(f).convert("RGB")])) @ loc.T).argmax()) for _, f in files]
        pred = gallery[top]
        np.savez(dst / f"{key}.npz", files=np.array([n for n, _ in files]), pred=pred,
                 err_km=C.haversine_km(np.asarray(p["gps"], float), pred))
        print("coarse", key, len(files), "images", flush=True)
    print("== done", flush=True)


if __name__ == "__main__":
    variant = sys.argv[sys.argv.index("--corpus") + 1] if "--corpus" in sys.argv else "loc200"
    main("protect_a" if variant == "all" else f"protect_a_{variant}")
