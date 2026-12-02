"""Figures of the first round (shapley_groups.py).

  fig_groups.png           a  share of the area and share of the evidence, by group
                           b  in how many photos the group is sensitive
                           c  evidence held by the sensitive players (cross-fitted) against their area, by scale
  fig_groups_examples.png  photos with their players; sensitive players in red, with their share of the
                           photo's evidence (mean over the scales with a positive total)

  python plot_groups.py [key ...]      keys = photos of the examples figure
"""
import json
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
import plotstyle as S  # noqa: E402
from players import load_players  # noqa: E402
from segment import RUNS, original  # noqa: E402

RADII = [1, 3, 10, 30, 100, 300, 1000, 3000]
AREA, EVID, SENS = "#CFD8DC", S.BLUE, S.RED
SHORT = {"terrain and water": "terrain, water", "buildings and structures": "buildings", "ground and roads": "ground, roads",
         "signs and street objects": "signs, street objects", "people and animals": "people, animals",
         "indoor and objects": "indoor objects"}


def fig_stats():
    st = json.loads((HERE / "groups_stats.json").read_text(encoding="utf-8"))
    S.apply_style(paper=True)
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.2), gridspec_kw=dict(width_ratios=[1.35, 0.9, 1.1]))
    names = list(st["groups"])[::-1]
    y = np.arange(len(names))

    ax = axs[0]
    area = np.array([st["groups"][g]["area"] for g in names]) * 100
    share = np.array([st["groups"][g]["share"] for g in names]) * 100
    ax.barh(y, area, color=AREA, height=0.62, label="share of the area")
    ax.hlines(y, share.min(1), share.max(1), color=EVID, lw=2)
    ax.plot(np.median(share, 1), y, "o", color=EVID, ms=7, mec="white", mew=1.2,
            label="share of the evidence\n(median and range over the 8 scales)")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("% of all photos")
    ax.set_title("a  Area against evidence", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2)

    ax = axs[1]
    n = np.array([st["groups"][g]["photos"] for g in names])
    k = np.array([st["groups"][g]["selected"] for g in names])
    ax.barh(y, n, color=AREA, height=0.62, label="photos with the group")
    ax.barh(y, k, color=SENS, height=0.62, label="sensitive")
    for i in range(len(names)):
        ax.text(n[i] + 0.6, i, f"{k[i]} / {n[i]}", va="center", fontsize=8.5, color=S.INK)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_xlim(0, n.max() + 9)
    ax.set_xlabel("photos")
    ax.set_title("b  Where the group is sensitive", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2)

    ax = axs[2]
    x = np.arange(len(RADII))
    cov = np.array([c["coverage"] for c in st["crossfit"]]) * 100
    ar = np.array([c["area"] for c in st["crossfit"]]) * 100
    ax.fill_between(x, cov[:, 1], cov[:, 2], color=EVID, alpha=0.15, lw=0)
    ax.plot(x, cov[:, 0], "-o", color=EVID, lw=2, ms=6, mec="white", label="their share of the evidence")
    ax.plot(x, ar[:, 0], "-", color="#78909C", lw=2, label="their share of the area")
    ax.set_xticks(x)
    ax.set_xticklabels(RADII)
    ax.set_ylim(0, max(100, np.nanmax(cov[:, 0]) + 10))
    ax.set_xlabel("scale r (km)")
    ax.set_ylabel("%")
    ax.set_title("c  The sensitive players", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2)

    for ax in axs:
        ax.grid(axis="y" if ax is axs[2] else "x", color="#ECEFF1", lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(f"Attacker-measured evidence of the vocabulary groups (GeoCLIP, {st['n_photos']} photos)", fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout()
    S.save(fig, str(HERE / "fig_groups.png"), dpi=200)


def fig_examples(keys):
    res = json.loads((RUNS / "shapley_groups.json").read_text(encoding="utf-8"))
    keys = keys or list(res)[:8]
    cols = 4
    rows = int(np.ceil(len(keys) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(4.6 * cols, 3.5 * rows), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, key in zip(axs.ravel(), keys):
        x = res[key]
        img = np.asarray(Image.open(original(key)).convert("RGB")).astype(float) / 255
        lab, names = load_players(key)
        phi, tot = np.array(x["phi"]), np.array(x["total"])
        ok = tot > 0
        share = (phi[:, ok] / tot[ok]).mean(1) if ok.any() else np.zeros(len(names))
        over = img.copy()
        for j in range(len(names)):
            m = lab == j
            c = np.array(matplotlib.colors.to_rgb(SENS if x["selected"][j] else "#455A64"))
            over[m] = (0.5 if x["selected"][j] else 0.72) * over[m] + (0.5 if x["selected"][j] else 0.28) * c
        ax.imshow(over)
        ax.contour(lab, levels=np.arange(len(names)) + 0.5, colors="white", linewidths=0.5)
        for j, n in enumerate(names):
            m = lab == j
            comp, k = ndi.label(m)
            big = comp == 1 + np.argmax(ndi.sum(m, comp, range(1, k + 1)))
            yy, xx = np.unravel_index(np.argmax(ndi.distance_transform_edt(big)), big.shape)
            h, w = lab.shape
            ax.text(np.clip(xx, 0.17 * w, 0.83 * w), np.clip(yy, 0.05 * h, 0.95 * h),
                    f"{SHORT.get(n, n)}  {100 * share[j]:.0f}% / {100 * x['area'][j]:.0f}%", fontsize=6.5,
                    ha="center", va="center", color="white",
                    bbox=dict(boxstyle="round,pad=0.2", fc=SENS if x["selected"][j] else "black", ec="none", alpha=0.8))
        ax.set_title(f"{key}: {int(np.sum(x['selected']))} of {len(names)} players sensitive", fontsize=8.5)
    fig.suptitle("Players of each photo: share of the photo's evidence / share of its area.  Red = sensitive.", fontsize=10,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(HERE / "fig_groups_examples.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    fig_stats()
    fig_examples(sys.argv[1:])
