"""Figures that show what the exponential mechanism does (for the report).

fig_mech_map.png      W_eps(.|L) over the 137 candidate cities for one image (bubble = probability) at
                      eps = 0.2, 1, 5, 50, with E[d(L,L')] and P(L'=L)
fig_mech_stats.png    median over all candidate cities of E[d(L,L')] and P(L'=L) vs eps
fig_mech_release.png  one image: protected region, then releases sampled at eps = 0.2, 1, 5, 50
                      (seed-fixed draws of L'), showing what an observer actually receives
Run: python experiments/mpl_eps_expmech/viz_mechanism.py [label substring]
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

RESULTS = HERE / "results"
RUN = RUNS / "c1" / "selected"
EPS_SHOW = [0.2, 1.0, 5.0, 50.0]
BLUE, RED, MUTED, GRID = "#2a78d6", "#e53935", "#6b6a64", "#e4e3dd"


def mech_map(g, L, path, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D, coords = g["D_km"], g["coords"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))
    for ax, eps in zip(axes.ravel(), EPS_SHOW):
        w = em.mechanism(D, eps)[L]
        order = np.argsort(w)
        ax.scatter(coords[:, 1], coords[:, 0], s=4, color=GRID, zorder=1)
        ax.scatter(coords[order, 1], coords[order, 0], s=8 + 900 * w[order], color=BLUE, alpha=0.55,
                   edgecolor="white", lw=0.4, zorder=2)
        ax.scatter([coords[L, 1]], [coords[L, 0]], marker="*", s=140, color=RED, zorder=3, label="true city L")
        ax.set_title(f"eps = {eps:g}:  P(L'=L) = {w[L]:.2f},  E[d(L,L')] = {w @ D[L]:.0f} km", fontsize=9, loc="left")
        ax.set_xlim(-180, 180)
        ax.set_ylim(-60, 80)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
    axes[0, 0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle(f"Exponential mechanism W_eps(L' | L) on the 137 candidate cities  (L = {label}); bubble area = probability",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def mech_stats(g, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = g["D_km"]
    eps = np.geomspace(0.05, 50, 60)
    ed, pl = [], []
    for e in eps:
        W = em.mechanism(D, e)
        ed.append(np.median((W * D).sum(1)))
        pl.append(np.median(np.diag(W)))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].plot(eps, ed, color=BLUE, lw=2)
    axes[0].set_ylabel("median E[d(L, L')] (km)")
    axes[0].set_yscale("log")
    axes[1].plot(eps, pl, color=BLUE, lw=2)
    axes[1].set_ylabel("median P(L' = L)")
    axes[1].set_ylim(0, 1)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("epsilon (nats / 1000 km)")
        ax.grid(True, color=GRID, lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.suptitle("How strong the mechanism is at each epsilon (median over the 137 true-city choices)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def mech_release(g, item, rec, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from viz_c import outline, region_of
    D, C = g["D_km"], g["clusters"]
    L = item["gt_cluster"]
    region, names = region_of(rec, item)
    orig = np.asarray(data.load_image(rec))
    rng = np.random.default_rng(int(np.frombuffer(item["image_id"].encode()[:8].ljust(8, b"0"), dtype=np.uint64)[0] % 2**32))
    panels = [(outline(orig, region), f"original; protected region: {', '.join(n[:18] for n in names[:2])}")]
    for eps in EPS_SHOW:
        w = em.mechanism(D, eps)[L]
        c = int(rng.choice(len(w), p=w))
        panels.append((np.asarray(Image.open(release_path(RUN, item["image_id"], c, 0))),
                       f"eps = {eps:g}: L' = {C[c][:22]} ({D[L, c]:.0f} km from L)"))
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.6))
    for ax, (img, title) in zip(axes.ravel(), panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=8.5, loc="left")
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(f"One release per epsilon (a random draw of L'), true city {item['gt_label']}: the region is re-drawn "
                 "as it would look at L'", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    want = sys.argv[1] if len(sys.argv) > 1 else "Paris"
    g = data.geometry()
    jobs, table = scores.load("c1", "selected")
    recs = {r["image_id"]: r for r in data.load_images()}
    item = next(it for it in jobs["images"] if want in it["gt_label"] and scores.complete(it, table[it["image_id"]]))
    mech_map(g, item["gt_cluster"], RESULTS / "fig_mech_map.png", item["gt_label"])
    mech_stats(g, RESULTS / "fig_mech_stats.png")
    mech_release(g, item, recs[item["image_id"]], RESULTS / "fig_mech_release.png")
    print("ok", item["gt_label"])


if __name__ == "__main__":
    main()
