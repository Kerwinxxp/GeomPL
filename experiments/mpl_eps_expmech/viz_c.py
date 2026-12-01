"""Visual examples for experiment C: what the mechanism releases and how GeoRanker reacts.

One row per image: original (protected region outlined) | location-free erase | re-render at the
true city | at the nearest other city | at a city ~1500 km away | at the farthest city | GeoRanker's
true-city evidence vs epsilon. Under each image: GeoRanker's p(true city) and its top-1 guess.
Run: python experiments/mpl_eps_expmech/viz_c.py [label substring ...]
Output: results/viz_c/<stem>.png
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runtime import ROOT, RUNS  # noqa: E402

sys.path.insert(0, str(ROOT))
import data  # noqa: E402
import expmech as em  # noqa: E402
import scores  # noqa: E402
from scores import release_path  # noqa: E402

OUT = HERE / "results" / "viz_c"
RUN = RUNS / "c1" / "selected"
DEFAULT = ["Slovenia", "Glasgow", "Istanbul", "Cuba"]
REPORT = "--report" in sys.argv          # 2-row layout for the PDF report


def region_of(rec, item):
    from extract_v2_greedy import cue_list
    from render import protected_region
    cues = cue_list(rec)
    raw = np.zeros_like(cues[0]["raw"])
    for i in item["cues"]:
        raw |= cues[i]["raw"]
    return protected_region(raw), [cues[i]["name"] for i in item["cues"]]


def outline(arr, mask, col=(230, 40, 40), width=3):
    from PIL import Image, ImageFilter
    m = Image.fromarray((mask * 255).astype(np.uint8))
    edge = (np.asarray(m.filter(ImageFilter.MaxFilter(2 * width + 1))) > 127) & ~mask
    out = arr.copy()
    out[edge] = col
    return out


def draw(item, rows, g, rec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    D, C = g["D_km"], g["clusters"]
    L = item["gt_cluster"]
    stem = Path(item["image_id"]).stem
    order = [int(i) for i in np.argsort(D[L], kind="stable") if i != L]
    near, far = order[0], order[-1]
    mid = min(order, key=lambda i: abs(D[L, i] - 1500))
    region, names = region_of(rec, item)
    orig = np.asarray(data.load_image(rec))

    def caption(lp):
        top = int(np.argmax(lp))
        return f"p(true) {np.exp(lp[L]):.3f} | top-1: {C[top][:22]}"

    panels = [(outline(orig, region), f"original (protected: {', '.join(n[:18] for n in names[:3])})",
               caption(rows["original"][0])),
              (np.asarray(Image.open(release_path(RUN, item["image_id"], "erase", 0))), "erase (no location)",
               caption(scores.seed_mean(rows["erase"])))]
    for c, label in ((L, "true city"), (near, "nearest"), (mid, "~1500 km"), (far, "farthest")):
        panels.append((np.asarray(Image.open(release_path(RUN, item["image_id"], c, 0))),
                       f"L' = {C[c][:24]} ({label}, {D[L, c]:.0f} km)", caption(rows[c][0])))
    n = len(D)
    logq = np.stack([scores.seed_mean(rows[c]) for c in range(n)])
    te = [em.true_evidence(logq, D, em.Design.exact(n), e, L) for e in np.geomspace(0.05, 50, 37)]

    if REPORT:                                        # 2 rows x 4: six panels + the curve spanning two cells
        fig = plt.figure(figsize=(13, 7.4))
        gs = fig.add_gridspec(2, 4)
        slots = [gs[0, 0], gs[0, 1], gs[0, 2], gs[0, 3], gs[1, 0], gs[1, 1]]
        curve_slot = gs[1, 2:]
    else:
        fig = plt.figure(figsize=(26, 3.9))
        gs = fig.add_gridspec(1, 7, width_ratios=[1] * 6 + [0.9])
        slots = [gs[0, k] for k in range(6)]
        curve_slot = gs[0, 6]
    for slot, (img, title, cap) in zip(slots, panels):
        ax = fig.add_subplot(slot)
        ax.imshow(img)
        ax.set_title(title, fontsize=8.5, loc="left")
        ax.text(0, -0.03, cap, transform=ax.transAxes, fontsize=8.5, va="top")
        ax.axis("off")
    ax = fig.add_subplot(curve_slot)
    ax.plot(np.geomspace(0.05, 50, 37), te, color="#2a78d6", lw=2)
    ax.axhline(0, color="#9a9890", lw=1)
    ax.set_xscale("log")
    ax.set_title("true-city evidence vs epsilon", fontsize=8.5, loc="left")
    ax.set_xlabel("epsilon (nats / 1000 km)", fontsize=8)
    ax.set_ylabel("log q(L) - eps=0 reference (nats)", fontsize=8)
    ax.tick_params(labelsize=7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.suptitle(f"true location: {item['gt_label']}", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{stem}{'_report' if REPORT else ''}.png"
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def main():
    g = data.geometry()
    jobs, table = scores.load("c1", "selected")
    recs = {r["image_id"]: r for r in data.load_images()}
    for w in [a for a in sys.argv[1:] if not a.startswith("--")] or DEFAULT:
        for item in jobs["images"]:
            if w in item["gt_label"] and scores.complete(item, table[item["image_id"]]):
                print(draw(item, table[item["image_id"]], g, recs[item["image_id"]]))
                break


if __name__ == "__main__":
    main()
