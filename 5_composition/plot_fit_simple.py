"""Simple two-panel view of the composition law (same data and fit as fit_composition.py; no new numbers).

  left   y = L_all against x = strongest single-cue L_k, every observation, with the line y = x
  right  the shape of the law on the two-cue photos: y = L_all / L_strongest against x = L_weaker / L_strongest,
         with the three candidate curves  add up (1 + x),  take the strongest (1),  fitted (1 + x^p)^(1/p)
Binned medians (10 quantile bins of x) are drawn on top of the points.

  <uv python 3.12> plot_fit_simple.py   -> fig_fit_simple.png / .pdf
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
import fit_composition as FC  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def binned(x, y, nbins=10, log=False):
    xs = np.log(x) if log else x
    edges = np.quantile(xs, np.linspace(0, 1, nbins + 1))
    cx, cy = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (xs >= lo) & (xs <= hi)
        if m.sum() >= 5:
            cx.append(np.median(x[m]))
            cy.append(np.median(y[m]))
    return np.array(cx), np.array(cy)


def main():
    from render_single import photos
    keys = [p["key"] for p in photos((2, 3, 4, 5)) if (FC.RUNS / "scores" / f"{p['key']}.npz").exists()]
    obs = [o for k in keys for o in FC.load_decoys(k)]
    stats = json.loads((HERE / "fit_stats.json").read_text(encoding="utf-8"))
    c, p = np.exp(stats["params"]["M3"])
    ok = [o for o in obs if o["L_all"] > 0 and min(o["L"]) > 0]
    y_all = np.array([o["L_all"] for o in ok])
    x_max = np.array([max(o["L"]) for o in ok])
    two = [o for o in ok if len(o["L"]) == 2]
    r = np.array([min(o["L"]) / max(o["L"]) for o in two])
    g = np.array([o["L_all"] / max(o["L"]) for o in two])

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6))
    fig.suptitle(f"Leakage of the whole photo vs leakage of its single cues  ({len(keys)} photos, {len(ok)} releases, "
                 "frozen GeoCLIP attacker)", fontsize=11)

    a.scatter(x_max, y_all, s=5, color="0.6", alpha=0.35, lw=0, label="one release (photo, ε, draw)")
    lim = (min(x_max.min(), y_all.min()) * 0.8, max(x_max.max(), y_all.max()) * 1.2)
    a.plot(lim, lim, "k--", lw=1.2, label="y = x  (whole photo = strongest cue)")
    bx, by = binned(x_max, y_all, log=True)
    a.plot(bx, by, "o-", color="#C00000", ms=5, lw=1.5, label="median of the points, by bin")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(lim); a.set_ylim(lim)
    a.set_xlabel("mPL of the strongest single cue   max_k L_k   (nats / 1000 km)")
    a.set_ylabel("mPL of the whole photo   L_all")
    a.set_title(f"A   whole-photo leakage ≈ strongest single cue   (held-out R² = {stats['cv']['M2']['r2']:.2f})", fontsize=10)
    a.legend(fontsize=8, loc="upper left", frameon=False)

    xx = np.linspace(0, 1, 200)
    b.scatter(r, g, s=6, color="0.6", alpha=0.35, lw=0, label=f"one release, {len(two)//36}-photo two-cue subset")
    b.plot(xx, 1 + xx, "-", color="#1F4E79", lw=1.5, label="add up:  L_all = L_1 + L_2")
    b.plot(xx, np.ones_like(xx), "-", color="#385723", lw=1.5, label="take the strongest:  L_all = L_1")
    b.plot(xx, c * (1 + xx ** p) ** (1 / p), "-", color="#C00000", lw=2.2,
           label=f"fitted:  L_all = {c:.2f}·(L_1^p + L_2^p)^(1/p),  p = {p:.1f}")
    bx, by = binned(r, g)
    b.plot(bx, by, "o", color="#C00000", ms=6, mec="white", label="median of the points, by bin")
    b.set_xlim(0, 1); b.set_ylim(0.5, 2.3)
    b.set_xlabel("weaker cue / stronger cue    L_2 / L_1")
    b.set_ylabel("whole photo / stronger cue    L_all / L_1")
    b.set_title("B   how the second cue adds to the first (two-cue photos)", fontsize=10)
    b.legend(fontsize=8, loc="upper left", frameon=False)
    for ax in (a, b):
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE / "fig_fit_simple.png", dpi=160)
    fig.savefig(HERE / "fig_fit_simple.pdf")
    print("two-cue photos", len(two) // 36, "obs", len(two), "| c, p =", c, p)


if __name__ == "__main__":
    main()
