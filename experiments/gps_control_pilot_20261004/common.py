"""Shared paths for the GPS-as-control pilot (2026-10-04).

Question: can a fake location Z (a GPS point) condition a local image generator directly,
without retrieving a single reference photograph?  The generator is SD1.5 inpainting plus
IP-Adapter; the condition is an image-embedding vector computed from Z only:

  geoclip_map   GeoCLIP location embedding of Z -> linear map -> IP-Adapter (ViT-H) space
  geoclip_soft  weighted average of corpus ViT-H embeddings, weights = GeoCLIP similarity to Z
  gps_knn       average ViT-H embedding of the 16 corpus photos nearest to Z by GPS
  text_city     no image condition, the city name in the text prompt
  none          no location condition at all (null arm)

The public corpus is YFCC4k (4,368 geotagged Flickr photos), independent of the dev images.
Everything lives in this folder and in D:/GeoBayes_runs/gps_control_pilot_20261004.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = Path("D:/GeoBayes_runs/gps_control_pilot_20261004")
CORPUS_DIR = ROOT / "data/yfcc4k/images"
CORPUS_META = ROOT / "data/yfcc4k/zip_yfcc4k_places365.csv"
GALLERY = ROOT / "output/location150_min1km_20261003/gallery.json"
HUB = Path.home() / ".cache/huggingface/hub"
IPA = next((HUB / "models--h94--IP-Adapter/snapshots").iterdir())
SD_INPAINT = HUB / "models--stable-diffusion-v1-5--stable-diffusion-inpainting/snapshots/8a4288a76071f7280aedbdb3253bdb9e9d5d84bb"
ARMS = ["none", "text_city", "gps_knn", "geoclip_soft", "geoclip_map"]


def activate(env):
    sys.path.insert(0, str(ROOT / "experiments/mpl_eps_expmech"))
    import runtime  # noqa: E402  (reuses the tested interpreter/site-packages wiring)
    runtime.activate(env)
    for p in (str(ROOT), str(HERE)):
        if p not in sys.path:
            sys.path.insert(0, p)


def haversine_km(a, b):
    import numpy as np
    a, b = np.radians(np.asarray(a, float)), np.radians(np.asarray(b, float))
    dlat = b[..., 0] - a[..., 0]
    dlon = b[..., 1] - a[..., 1]
    h = np.sin(dlat / 2) ** 2 + np.cos(a[..., 0]) * np.cos(b[..., 0]) * np.sin(dlon / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
