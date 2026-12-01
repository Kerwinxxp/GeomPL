"""Shared definitions for the multiscale cue-leakage pilot (2026-10-05).

Question: on real photos, how much location evidence does each cue region carry, and at which
spatial scale?  A cue is removed by marginalisation (the attacker's belief averaged over K
location-agnostic inpaintings of the region), and its contribution is the change of the
attacker's log-belief field over a per-image multiscale candidate set:

  candidates   the true location s, rings of 8 points at RADII km around s, and the 150 global
               locations of the frozen support (anchors)
  field        Delta_A(z) = log q(z | Y) - log q(z | Y with A removed)
  scale        pairs (z, z') at distance d are evidence about scale d; the profile of the
               field over d is the cue's multiscale leakage

Everything lives in this folder and in D:/GeoBayes_runs/cue_scale_pilot_20261005.
"""
import os
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = Path(os.environ.get("GEOBAYES_RUNS", "D:/GeoBayes_runs")) / "cue_scale_pilot_20261005"
GALLERY = ROOT / "output/location150_min1km_20261003/gallery.json"
IMAGES = ROOT / "data/subset200_hires.jsonl"
SAM3 = ROOT / "cue_extract/results_sam3"
YFCC_DIR = ROOT / "data/yfcc4k/images"
YFCC_META = ROOT / "data/yfcc4k/zip_yfcc4k_places365.csv"
HUB = Path.home() / ".cache/huggingface/hub"
SD_INPAINT = HUB / "models--stable-diffusion-v1-5--stable-diffusion-inpainting/snapshots/8a4288a76071f7280aedbdb3253bdb9e9d5d84bb"

RADII = [1, 3, 10, 30, 100, 300, 1000, 3000]
BEARINGS = 8
EARTH_KM = 6371.0
N_IMAGES = 100
N_CUES = 3
SEEDS_SINGLE = list(range(8))       # single-cue removals: two disjoint K=4 halves
SEEDS_OTHER = list(range(4))        # pair / all removals and null regions
PROMPT = "a photo, natural continuation of the surrounding scene"
NEGATIVE = "text, letters, words, logo, watermark, sign, blurry, distorted, collage, gray patch"


def activate(env):
    sys.path.insert(0, str(ROOT / "experiments/mpl_eps_expmech"))
    import runtime
    runtime.activate(env)
    sys.path.insert(0, str(HERE))


def sha_order(items, tag):
    return sorted(items, key=lambda s: hashlib.sha256(f"{tag}|{s}".encode()).hexdigest())


def haversine_km(a, b):
    import numpy as np
    a, b = np.radians(np.asarray(a, float)), np.radians(np.asarray(b, float))
    h = (np.sin((b[..., 0] - a[..., 0]) / 2) ** 2
         + np.cos(a[..., 0]) * np.cos(b[..., 0]) * np.sin((b[..., 1] - a[..., 1]) / 2) ** 2)
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def pairwise_km(p):
    import numpy as np
    p = np.asarray(p, float)
    return haversine_km(p[:, None, :], p[None, :, :])


def destination(lat, lon, bearing_deg, dist_km):
    import numpy as np
    la, lo, b = np.radians(lat), np.radians(lon), np.radians(bearing_deg)
    d = dist_km / EARTH_KM
    la2 = np.arcsin(np.sin(la) * np.cos(d) + np.cos(la) * np.sin(d) * np.cos(b))
    lo2 = lo + np.arctan2(np.sin(b) * np.sin(d) * np.cos(la), np.cos(d) - np.sin(la) * np.sin(la2))
    return float(np.degrees(la2)), float((np.degrees(lo2) + 540) % 360 - 180)


def candidates(lat, lon):
    """-> (gps array (N, 2), kind list). Index 0 is the true location; then rings; then anchors.
    Ring bearings are rotated by the golden angle per ring so rings do not line up."""
    import numpy as np
    pts, kind = [(round(lat, 4), round(lon, 4))], ["center"]
    for i, r in enumerate(RADII):
        for j in range(BEARINGS):
            la, lo = destination(lat, lon, 137.5 * i + 360.0 * j / BEARINGS, r)
            pts.append((round(la, 4), round(lo, 4)))
            kind.append(f"ring{r}")
    gallery = json.loads(GALLERY.read_text(encoding="utf-8"))
    for g in gallery:
        p = (round(g["gps"][0], 4), round(g["gps"][1], 4))
        if haversine_km(np.array(pts), np.array(p)).min() > 0.5:
            pts.append(p)
            kind.append("anchor")
    return np.array(pts), kind


def logsoftmax(x):
    import numpy as np
    x = np.asarray(x, float)
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))
