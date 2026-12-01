"""Inputs shared by every step: gallery geometry, images with their true city, and
per-category cue masks.

- Secret space C = the 138 gallery labels merged at 2 km into representatives (137 points).
  Beliefs over the 138 labels are summed onto their representative.
- Images = data/subset200_hires.jsonl; the true city is the cached reverse-geocode label,
  which is always a gallery label.
- A category mask is the union of every maskable, non-degenerate cue of that category
  (cue_extract.common.cue_masks filtering), in the SAM3 record's (W, H) frame; images are
  resized to that frame before rendering and scoring.
"""
import json
from functools import lru_cache

import numpy as np
from PIL import Image

from runtime import ROOT

GALLERY = ROOT / "data/gallery_v2.json"
IMAGES = ROOT / "data/subset200_hires.jsonl"
GT_LABELS = ROOT / "data/gt_labels_cache.json"
SAM3 = ROOT / "cue_extract/results_sam3"
MERGE_KM = 2.0
CATEGORIES = ["environment", "architecture", "commercial/cultural"]
EARTH_KM = 6371.0


def load_gallery():
    return [g for g in json.loads(GALLERY.read_text(encoding="utf-8")) if g.get("gps")]


def haversine_matrix(latlon):
    p = np.radians(np.asarray(latlon, float))
    la, lo = p[:, 0], p[:, 1]
    a = (np.sin((la[:, None] - la) / 2) ** 2
         + np.cos(la[:, None]) * np.cos(la) * np.sin((lo[:, None] - lo) / 2) ** 2)
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


@lru_cache(maxsize=1)
def geometry():
    """-> dict(labels, clusters, label_to_cluster (index array), coords, D_km)."""
    from belief_elicit.geometry import cluster_representatives
    gallery = load_gallery()
    coords = {g["label"]: g["gps"] for g in gallery}
    rep = cluster_representatives(coords, MERGE_KM)
    clusters = sorted(set(rep.values()))
    index = {c: i for i, c in enumerate(clusters)}
    labels = [g["label"] for g in gallery]
    latlon = np.array([coords[c] for c in clusters])
    return dict(labels=labels, clusters=clusters,
                label_to_cluster=np.array([index[rep[lab]] for lab in labels]),
                coords=latlon, D_km=haversine_matrix(latlon))


def merge_logprobs(label_logprobs):
    """(..., 138) log-probs over labels -> (..., 137) log-probs over clusters."""
    g = geometry()
    lp = np.asarray(label_logprobs, float)
    n = len(g["clusters"])
    out = np.full(lp.shape[:-1] + (n,), -np.inf)
    for j in range(n):
        cols = np.flatnonzero(g["label_to_cluster"] == j)
        out[..., j] = np.logaddexp.reduce(lp[..., cols], axis=-1)
    return out


def rewards_to_logprobs(rewards, tau=1.0):
    r = np.asarray(rewards, float) / tau
    return r - np.logaddexp.reduce(r, axis=-1, keepdims=True)


def load_images():
    gt = json.loads(GT_LABELS.read_text(encoding="utf-8"))
    g = geometry()
    label_index = {lab: i for i, lab in enumerate(g["labels"])}
    out = []
    for line in IMAGES.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        lab = gt[f"{r['lat']:.5f},{r['lon']:.5f}"]
        r["gt_label"] = lab
        r["gt_cluster"] = int(g["label_to_cluster"][label_index[lab]])
        r["abs_path"] = str(ROOT / r["path"])
        out.append(r)
    return out


def sam3_record(rec):
    p = SAM3 / (rec["image_id"] + ".json")
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def frame_size(rec):
    s = sam3_record(rec)
    return tuple(s["image_size"]) if s else None


def load_image(rec):
    """The source image in the SAM3 (W, H) frame, RGB."""
    size = frame_size(rec)
    img = Image.open(rec["abs_path"]).convert("RGB")
    return img.resize(size, Image.BICUBIC) if size and img.size != size else img


def eligible_images(category, min_frac=0.01, max_frac=0.40):
    """Images whose `category` mask covers [min_frac, max_frac] of the frame, in a fixed
    SHA256 order of "category|image_id" (so the first n form a pre-registered sample)."""
    import hashlib
    out = []
    for rec in load_images():
        mask, names = category_mask(rec, category)
        if mask is None:
            continue
        frac = float(mask.mean())
        if min_frac <= frac <= max_frac:
            out.append(dict(rec, mask_frac=frac, cues=names))
    return sorted(out, key=lambda r: hashlib.sha256(f"{category}|{r['image_id']}".encode()).hexdigest())


def category_mask(rec, category):
    """Union mask of one category's usable cues -> (bool array H x W, [cue texts]) or (None, [])."""
    from cue_extract.common import cue_masks
    got = cue_masks(str(SAM3 / (rec["image_id"] + ".json")))
    if got is None:
        return None, []
    cues, cats, masks, (W, H) = got
    union = np.zeros((H, W), bool)
    names = []
    for c, cat, m in zip(cues, cats, masks):
        if cat == category:
            union |= m
            names.append(c)
    return (union if union.any() else None), names
