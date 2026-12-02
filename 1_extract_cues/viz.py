"""Figures of step 1 (SAM 3 only).

  fig_partition_<n>.png  photo | its partition, region names written on the regions (12 photos per sheet)
  fig_star_hits.png      crops of the raw hits of the location-specific words, to judge precision by eye

  python viz.py [partition|star]
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
from partition import load_partition  # noqa: E402
from segment import load_raw, original, photos  # noqa: E402
from vocab import STAR, WORDS  # noqa: E402

CMAP = plt.get_cmap("tab20")
COLOR = {w: CMAP((7 * i) % 20)[:3] for i, w in enumerate(WORDS)}
COLOR["other"] = (0.35, 0.35, 0.35)


def image(key):
    return np.asarray(Image.open(original(key)).convert("RGB"))


def draw_partition(ax, img, lab, names):
    over = img.astype(float) / 255
    for i, n in enumerate(names):
        m = lab == i
        if m.any():
            over[m] = 0.45 * over[m] + 0.55 * np.array(COLOR[n])
    ax.imshow(over)
    for i, n in enumerate(names):
        m = lab == i
        if not m.any():
            continue
        comp, k = ndi.label(m)
        big = comp == 1 + np.argmax(ndi.sum(m, comp, range(1, k + 1)))
        y, x = np.unravel_index(np.argmax(ndi.distance_transform_edt(big)), big.shape)
        ax.text(x, y, f"{'*' if n in STAR else ''}{n} {100 * m.mean():.0f}%", fontsize=6.5, ha="center", va="center",
                color="white", bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.65))
    ax.contour(lab, levels=np.arange(len(names)) + 0.5, colors="white", linewidths=0.4)


def fig_partition(per_sheet=12):
    keys = [p["key"] for p in photos()]
    for s in range(0, len(keys), per_sheet):
        chunk = keys[s:s + per_sheet]
        fig, axs = plt.subplots(4, 6, figsize=(21, 10.5))
        for ax in axs.ravel():
            ax.axis("off")
        for j, key in enumerate(chunk):
            img = image(key)
            lab, names = load_partition(key)
            a, b = axs.ravel()[2 * j], axs.ravel()[2 * j + 1]
            a.imshow(img)
            a.set_title(key, fontsize=8)
            draw_partition(b, img, lab, names)
            b.set_title(f"{len(names) - 1} regions + other", fontsize=8)
        fig.tight_layout()
        fig.savefig(HERE / f"fig_partition_{s // per_sheet + 1}.png", dpi=110)
        plt.close(fig)


def fig_star(per_word=10):
    keys = [p["key"] for p in photos()]
    hits = {w: [] for w in WORDS if w in STAR}
    for key in keys:
        masks, names, scores = load_raw(key)
        for m, n, s in zip(masks, names, scores):
            if n in hits:
                hits[n].append((float(s), key, m))
    fig, axs = plt.subplots(len(hits), per_word, figsize=(1.7 * per_word, 1.75 * len(hits)))
    for r, (w, hs) in enumerate(hits.items()):
        rng = np.random.default_rng(0)
        pick = [hs[i] for i in rng.permutation(len(hs))[:per_word]]      # a random sample, not the best hits
        for c in range(per_word):
            ax = axs[r, c]
            ax.set_xticks([]), ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(f"{w}\n{len(hs)} hits", fontsize=7.5, rotation=0, ha="right", va="center")
            if c >= len(pick):
                for sp in ax.spines.values():
                    sp.set_visible(False)
                continue
            s, key, m = pick[c]
            ys, xs = np.where(m)
            pad = int(0.6 * max(ys.max() - ys.min(), xs.max() - xs.min(), 30))
            y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, m.shape[0])
            x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, m.shape[1])
            ax.imshow(image(key)[y0:y1, x0:x1])
            ax.contour(m[y0:y1, x0:x1], levels=[0.5], colors="#FFEB3B", linewidths=1.0)
            ax.set_title(f"{s:.2f}", fontsize=6.5, pad=1)
    fig.tight_layout()
    fig.savefig(HERE / "fig_star_hits.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    what = sys.argv[1:] or ["partition", "star"]
    if "partition" in what:
        fig_partition()
    if "star" in what:
        fig_star()
