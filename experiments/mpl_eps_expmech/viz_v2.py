"""Visual comparison of cue extractions for a few images (one PNG per image).

Panels: original | original extraction (cue_extract) | v2 extraction | the fewest greedy-ordered
v2 cues that remove at least half of GeoRanker's true-city evidence, grayed.
Both extractions use one legend of six display groups, so the panels are comparable.
Run: python experiments/mpl_eps_expmech/viz_v2.py [stem ...]   (default: a fixed pilot selection)
Output: results/viz/<stem>.png
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runtime import ROOT, RUNS  # noqa: E402

sys.path.insert(0, str(ROOT))
import data  # noqa: E402
from render import GRAY, protected_region  # noqa: E402

OUT = HERE / "results" / "viz"
V2 = RUNS / "extract_v2"
GROUPS = {  # display group -> (colour, member categories of either extraction)
    "buildings, landmarks": ("#2a78d6", {"architecture", "landmarks/buildings"}),
    "people, commerce": ("#eb6834", {"commercial/cultural", "people/clothing"}),
    "nature": ("#008300", {"vegetation", "terrain/water", "environment"}),
    "road, vehicles": ("#eda100", {"road/infrastructure", "vehicles/license plates"}),
    "text, signs": ("#e87ba4", {"text/signage"}),
    "sky": ("#1baf7a", {"sky/weather"}),
}
OTHER = "#9a9890"
DEFAULT = ["Bangkok", "Pilsen", "Reykjavik", "Tulum", "New York"]


def group_of(category):
    for name, (col, members) in GROUPS.items():
        if category in members:
            return name, col
    return "other", OTHER


def hex_rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)


def overlay(arr, layers):
    """layers: list of (mask, colour); later layers drawn on top."""
    out = arr.astype(float).copy()
    for m, col in layers:
        out[m] = 0.45 * out[m] + 0.55 * hex_rgb(col)
    return out.clip(0, 255).astype(np.uint8)


def old_layers(rec):
    from cue_extract.common import cue_masks
    got = cue_masks(str(data.SAM3 / (rec["image_id"] + ".json")))
    if not got:
        return [], []
    cues, cats, masks, _ = got
    return [(m, group_of(c)[1]) for m, c in zip(masks, cats)], [group_of(c)[0] for c in cats]


def v2_layers(v2):
    from cue_extract.rle import rle_to_mask
    layers, groups = [], []
    for c in sorted(v2["clues"], key=lambda c: -sum(i["area"] for i in c["instances"])):   # big first
        if not c["instances"]:
            continue
        m = np.zeros((v2["image_size"][1], v2["image_size"][0]), bool)
        for i in c["instances"]:
            m |= rle_to_mask(i["mask_rle"])
        g, col = group_of(c["category"])
        layers.append((m, col))
        groups.append(g)
    return layers, groups


def greedy_state(rec, arr):
    from cue_extract.rle import rle_to_mask
    path = V2 / "greedy" / (Path(rec["image_id"]).stem + ".json")
    if not path.exists():
        return None, "greedy order not computed"
    res = json.loads(path.read_text(encoding="utf-8"))
    e0 = res["evidence0"]
    v2 = json.loads((V2 / "cues" / (Path(rec["image_id"]).stem + ".json")).read_text(encoding="utf-8"))
    kept = [c for c in sorted(v2["clues"], key=lambda c: c["round"]) if c["instances"]]
    m = np.zeros(arr.shape[:2], bool)
    names = []
    for s in res["sequence"]:
        for i in kept[s["cue"]]["instances"]:
            m |= rle_to_mask(i["mask_rle"])
        names.append(s["name"])
        if e0 > 0 and s["evidence_georanker"] <= 0.5 * e0:
            break
    prot = protected_region(m)
    a = arr.copy()
    a[prot] = GRAY
    share = s["evidence_georanker"] / e0 if e0 > 0 else float("nan")
    return a, (f"{len(names)} cue(s), {prot.mean():.0%} of image -> {share:.0%} of evidence left\n"
               + "; ".join(n[:28] for n in names[:4]) + (" ..." if len(names) > 4 else ""))


def draw(rec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    stem = Path(rec["image_id"]).stem
    v2 = json.loads((V2 / "cues" / (stem + ".json")).read_text(encoding="utf-8"))
    arr = np.asarray(data.load_image(rec))
    ol, og = old_layers(rec)
    vl, vg = v2_layers(v2)
    gs, gtext = greedy_state(rec, arr)
    cov_old = protected_region(np.any([m for m, _ in ol], 0)).mean() if ol else 0.0
    cov_v2 = protected_region(np.any([m for m, _ in vl], 0)).mean() if vl else 0.0
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.3))
    panels = [(arr, f"original - true city: {rec['gt_label']}"),
              (overlay(arr, ol), f"original extraction: {len(ol)} cues, {cov_old:.0%} of image"),
              (overlay(arr, vl), f"v2 extraction: {len(vl)} cues, {cov_v2:.0%} of image"),
              (gs if gs is not None else arr, "fewest cues removing half of GeoRanker's evidence")]
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=9, loc="left")
        ax.axis("off")
    axes[3].text(0, -0.02, gtext, transform=axes[3].transAxes, fontsize=8, va="top")
    glob = [g["name"] for g in v2["global_clues"]][:5]
    axes[2].text(0, -0.02, "global (not maskable): " + (", ".join(glob) if glob else "none"),
                 transform=axes[2].transAxes, fontsize=8, va="top", wrap=True)
    used = [g for g in GROUPS if g in set(og) | set(vg)] + (["other"] if "other" in set(og) | set(vg) else [])
    handles = [Patch(color=GROUPS[g][0] if g in GROUPS else OTHER, label=g) for g in used]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{stem}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def main():
    wanted = sys.argv[1:] or DEFAULT
    recs = [r for r in data.load_images() if (V2 / "cues" / (Path(r["image_id"]).stem + ".json")).exists()]
    pilot = {p.name for p in (RUNS / "v1_mining").iterdir() if p.is_dir()}
    seen = set()
    for w in wanted:
        for r in recs:
            stem = Path(r["image_id"]).stem
            if (w == stem or (w in r["gt_label"] and stem in pilot)) and r["gt_label"] not in seen:
                seen.add(r["gt_label"])
                print(draw(r))
                break


if __name__ == "__main__":
    main()
