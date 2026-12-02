"""Aggregate of the per-photo view over all 150 photos (asked by the user on 2026-10-27).

The per-photo figure (plot_per_photo.py) shows, for six photos, the mPL of each cue redrawn alone and of all cues
redrawn together.  This file aggregates the same curves over every photo, grouped by the number of cues.  Fixed
before the numbers were computed (the "strongest cue" reading had been seen post hoc on 2026-10-27 in a scratch
check; it is made a pre-specified reading here with the definition below):
  per photo, eps   L_k = mPL of single-cue release k (mean over the 4 draws);  L_all = mPL of the full release
                   strongest = max_k L_k;  mean alone = mean_k L_k;  sum = sum_k L_k
  over photos      median [quartiles] of each; ratios L_all / strongest and L_all / sum per photo, median and mean
                   with 95% bootstrap interval (2000 resamples, seed 0); photos where L_all < strongest
  groups           n = 2, 3, 4, 5 cues (65 / 66 / 14 / 5 photos) and all 150
Figure: one panel per n, mPL against eps: strongest cue alone, mean cue alone, all together, sum of the cues alone.

  <uv python 3.12> analyze_all_photos.py   -> ANALYSIS_all_photos.md, all_photos_stats.json, fig_all_photos.png / .pdf
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
import plot_per_photo as PP  # noqa: E402  (activates streetclip)

import numpy as np  # noqa: E402

RESAMPLES, SEED = 2000, 0


def main():
    from render_single import photos
    keys = [p["key"] for p in photos((2, 3, 4, 5)) if (PP.RUNS / "scores" / f"{p['key']}.npz").exists()]
    rows = []
    for k in keys:
        eps, cues, La, Lk = PP.curves(k)
        m = Lk.mean(2)                                   # cue x eps
        rows.append(dict(key=k, n=len(cues), all=La.mean(1).tolist(), strongest=m.max(0).tolist(),
                         mean_alone=m.mean(0).tolist(), sum=m.sum(0).tolist()))
    eps = [float(e) for e in eps]
    ns = np.array([r["n"] for r in rows])
    rng = np.random.default_rng(SEED)
    med = lambda X: f"{np.median(X):.2f} [{np.percentile(X, 25):.2f}, {np.percentile(X, 75):.2f}]"  # noqa: E731
    L = [f"# All {len(rows)} photos: one cue alone against all cues together (mPL, nats / 1000 km)\n",
         "Per photo: mean over the 4 draws; over photos: median [quartiles].  Definitions in analyze_all_photos.py.\n",
         "| group | eps | strongest cue alone | mean cue alone | all together | sum of cues alone | together / strongest: median | mean [95%] | together < strongest | together / sum: median |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    groups = [(f"{n} cues", ns == n) for n in (2, 3, 4, 5)] + [("all", ns >= 2)]
    for name, sel in groups:
        sub = [r for r, s in zip(rows, sel) if s]
        idx = rng.integers(0, len(sub), (RESAMPLES, len(sub)))
        for e in (0.05, 1, 10):
            i = eps.index(e)
            g = lambda key: np.array([r[key][i] for r in sub])  # noqa: E731
            rs, rsum = g("all") / g("strongest"), g("all") / g("sum")
            b = rs[idx].mean(1)
            L.append(f"| {name} ({len(sub)}) | {e:g} | {med(g('strongest'))} | {med(g('mean_alone'))} | {med(g('all'))} | "
                     f"{med(g('sum'))} | {np.median(rs):.2f} | {rs.mean():.2f} [{np.percentile(b, 2.5):.2f}, {np.percentile(b, 97.5):.2f}] | "
                     f"{int(np.sum(rs < 1))} / {len(sub)} | {np.median(rsum):.2f} |")
    (HERE / "ANALYSIS_all_photos.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (HERE / "all_photos_stats.json").write_text(json.dumps(dict(eps=eps, rows=rows)), encoding="utf-8")
    print("\n".join(L))
    figure(rows, np.array(eps), ns)


def figure(rows, eps, ns):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    import plotstyle as P
    P.apply_style(paper=True)
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.6), sharex=True)
    for ax, n in zip(axs, (2, 3, 4, 5)):
        sub = [r for r in rows if r["n"] == n]
        for key, name, col, ls, lw in (("sum", "arithmetic sum of the cues alone", "#78909C", ":", 1.4),
                                       ("strongest", "strongest single cue alone", P.BLUE, "-", 1.8),
                                       ("mean_alone", "average single cue alone", P.CYAN, "-", 1.5)):
            m = np.median([r[key] for r in sub], 0)
            ax.plot(eps, m, color=col, ls=ls, lw=lw, marker="o" if ls == "-" else None, ms=3.5, label=name)
            ax.annotate(f"{m[-1]:.2f}", (eps[-1], m[-1]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.5, color=col)
        m = np.median([r["all"] for r in sub], 0)
        ax.plot(eps, m, color=P.RED, lw=3.2, marker="o", ms=5, zorder=5, label="ALL cues together = the actual release",
                path_effects=[pe.Stroke(linewidth=5.5, foreground="white"), pe.Normal()])
        ax.annotate(f"{m[-1]:.2f}", (eps[-1], m[-1]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9,
                    color=P.RED, fontweight="bold")
        ax.set_title(f"{n} sensitive cues  ·  {len(sub)} photos", fontsize=10.5, loc="left", fontweight="bold")
        ax.set_xlim(-0.3, eps[-1] + 1.2)
        ax.set_xticks(range(0, int(eps[-1]) + 1, 2))
        ax.set_ylim(0, None)
        ax.grid(color="#ECEFF1", lw=0.6)
        ax.set_axisbelow(True)
    axs[0].legend(frameon=False, fontsize=8, loc="upper left")
    axs[0].set_ylabel("mPL (nats / 1000 km), median over photos", fontsize=10)
    fig.supxlabel("ε (nats / 1000 km)")
    fig.suptitle("All 150 photos: the actual release (all cues together) tracks the strongest single cue, not the sum",
                 fontsize=12, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        P.save(fig, str(HERE / f"fig_all_photos.{ext}"), dpi=180)


if __name__ == "__main__":
    main()
