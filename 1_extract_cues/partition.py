"""Step 1c: turn the SAM 3 masks of a photo into one partition of the frame (every pixel in exactly one region).

Rule (fixed before any attacker result on these regions):
  1. all instances of a word are merged into one mask per word
  2. two words whose masks coincide (IoU > IOU_SAME) name the same region: the word with the higher
     mean SAM 3 score is kept
  3. a pixel goes to the smallest mask that covers it (a window inside a building is "window")
  4. a region below MIN_AREA of the frame is folded into "other"; a location-specific word (vocab.STAR)
     is kept down to STAR_MIN_AREA
  5. pixels no mask covers are "other"
  6. (added 2026-10-12, decided by the user after the first run of the group game) "other" keeps only its solid
     parts: thin slivers along region borders (what a morphological opening of radius THIN of the short side
     removes) and connected pieces below STAR_MIN_AREA of the frame go to the nearest pixel that is not such a
     sliver.  Reason: redrawing "other" otherwise redraws the outline of every region next to it.
     The partition of the first run is kept in RUNS/partition_v1.

Writes RUNS/partition/<key>.npz (label map, names; label 0 = "other") and partition_stats.json here.
  python partition.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
from analyze_vocab import IOU_SAME, word_masks  # noqa: E402
from segment import RUNS, photos  # noqa: E402
from vocab import GROUP_OF, STAR  # noqa: E402

MIN_AREA, STAR_MIN_AREA, THIN = 0.01, 0.001, 0.01


def solid_other(lab):
    """Rule 6: reassign the thin and the tiny parts of "other" (label 0) to the nearest remaining pixel."""
    other = lab == 0
    cross = ndi.generate_binary_structure(2, 1)
    r = max(2, round(THIN * min(lab.shape)))
    solid = ndi.binary_dilation(ndi.binary_erosion(other, cross, iterations=r), cross, iterations=r) & other
    comp, k = ndi.label(solid)
    if k:
        small = np.flatnonzero(ndi.sum(solid, comp, range(1, k + 1)) < STAR_MIN_AREA * lab.size) + 1
        solid &= ~np.isin(comp, small)
    loose = other & ~solid
    if not loose.any() or loose.all():
        return lab
    iy, ix = ndi.distance_transform_edt(loose, return_distances=False, return_indices=True)
    return lab[iy, ix]


def partition(key):
    """label map (H x W, 0 = other) and the region names, names[0] == 'other'."""
    wm = word_masks(key)
    kept = []
    for w in sorted(wm, key=lambda w: -wm[w][1]):
        m = wm[w][0]
        if all((m & wm[k][0]).sum() / (m | wm[k][0]).sum() <= IOU_SAME for k in kept):
            kept.append(w)
    kept.sort(key=lambda w: -wm[w][0].sum())           # large first, so smaller masks overwrite
    shape = tuple(np.load(RUNS / "masks_raw" / f"{key}.npz")["shape"])   # no word hit (2026-10-18): all "other" (rule 5)
    lab = np.zeros(shape, np.int16)
    for i, w in enumerate(kept, 1):
        lab[wm[w][0]] = i
    names, out = ["other"], np.zeros(shape, np.uint8)
    for i, w in enumerate(kept, 1):
        a = (lab == i).mean()
        if a >= (STAR_MIN_AREA if w in STAR else MIN_AREA):
            names.append(w)
            out[lab == i] = len(names) - 1
    return solid_other(out), names


def load_partition(key):
    d = np.load(RUNS / "partition" / f"{key}.npz")
    return d["labels"], d["names"].tolist()


def main():
    plan = photos()
    (RUNS / "partition").mkdir(parents=True, exist_ok=True)
    rows, word_n, word_area = [], Counter(), Counter()
    for p in plan:
        key = p["key"]
        if (RUNS / "partition" / f"{key}.npz").exists():      # kept: the coalitions already rendered were cut from it
            lab, names = load_partition(key)
        else:
            lab, names = partition(key)
            np.savez_compressed(RUNS / "partition" / f"{key}.npz", labels=lab, names=np.array(names))
        areas = [float((lab == i).mean()) for i in range(len(names))]
        rows.append(dict(key=key, regions=len(names) - 1, other=areas[0],
                         names=names[1:], areas=areas[1:], groups=sorted({GROUP_OF[n] for n in names[1:]}),
                         star=[n for n in names[1:] if n in STAR]))
        for n, a in zip(names[1:], areas[1:]):
            word_n[n] += 1
            word_area[n] += a
    nreg = np.array([r["regions"] for r in rows])
    ngrp = np.array([len(r["groups"]) for r in rows])
    oth = np.array([r["other"] for r in rows])
    stats = dict(n_photos=len(rows), regions_per_photo=dict(sorted(Counter(nreg.tolist()).items())),
                 groups_per_photo=dict(sorted(Counter(ngrp.tolist()).items())),
                 other_mean=float(oth.mean()), other_median=float(np.median(oth)), other_max=float(oth.max()),
                 photos_with_star=int(sum(bool(r["star"]) for r in rows)),
                 words_as_region={w: dict(photos=n, mean_area=word_area[w] / n) for w, n in word_n.most_common()},
                 photos=rows)
    (HERE / "partition_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(f"{len(rows)} photos; regions per photo: median {np.median(nreg):.0f}, range {nreg.min()}-{nreg.max()}, "
          f"<= 6 regions: {(nreg <= 6).sum()} photos")
    print("regions per photo:", stats["regions_per_photo"])
    print("vocabulary groups present per photo:", stats["groups_per_photo"])
    print(f"'other': mean {100 * oth.mean():.0f}%, median {100 * np.median(oth):.0f}%, max {100 * oth.max():.0f}%")
    print(f"photos with a location-specific region: {stats['photos_with_star']}")
    print("words as regions:", ", ".join(f"{w} {d['photos']}" for w, d in stats["words_as_region"].items()))


if __name__ == "__main__":
    main()
