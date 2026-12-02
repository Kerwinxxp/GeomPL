"""mPL against eps for one cue alone and for both cues together, on one axis (asked by the user on 2026-10-22).

No new measurement: reads stage1_stats.json (analyze_stage1.py).  Lines, median over the 65 two-cue photos (per photo:
mean over the 4 draws):
  one cue alone          mean over the photo's two single-cue releases of their mPL, (L_1 + L_2) / 2
  both cues together     the full release, L_all
  sum of the two alone   L_1 + L_2, what adding the single-cue mPLs would predict
  if the fields added    L(F_1 + F_2), the mPL of the summed evidence fields (dashed)
Quartile band on the two measured lines only (no mPL = eps line: it would squash the curves).

  <uv python 3.12> plot_mpl_lines.py   -> fig_stage1_mpl.png / .pdf
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
import common as C  # noqa: E402

C.activate("streetclip")

import numpy as np  # noqa: E402


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plotstyle as P
    P.apply_style(paper=True)
    rows = json.loads((HERE / "stage1_stats.json").read_text(encoding="utf-8"))
    eps = np.array(rows[0]["eps"], float)
    G = lambda k: np.array([r[k] for r in rows], float)  # noqa: E731
    L1, L2, La, Ls = G("L_1"), G("L_2"), G("L_all"), G("L_sum")
    series = [("one cue alone (mean of the two)", (L1 + L2) / 2, P.BLUE, "-", True),
              ("both cues together (measured)", La, P.RED, "-", True),
              ("sum of the two alone, L₁ + L₂", L1 + L2, P.INK, "-", False),
              ("if the evidence fields added, L(F₁ + F₂)", Ls, P.ORANGE, "--", False)]
    fig, ax = plt.subplots(figsize=(7.6, 5))
    for name, X, col, ls, band in series:
        m = np.median(X, 0)
        if band:
            ax.fill_between(eps, np.percentile(X, 25, 0), np.percentile(X, 75, 0), color=col, alpha=0.12, lw=0)
        ax.plot(eps, m, color=col, lw=2.4 if band else 1.8, ls=ls, marker="o" if band else None, ms=4.5, label=name)
        ax.annotate(f"{m[-1]:.2f}", (eps[-1], m[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=col)
    ax.set_xlim(-0.3, eps[-1] + 0.9)
    ax.set_xticks(range(0, int(eps[-1]) + 1))
    ax.set_ylim(0, None)
    ax.set_xlabel("ε (nats / 1000 km)", fontsize=10.5)
    ax.set_ylabel("mPL (nats / 1000 km)", fontsize=10.5)
    ax.set_title(f"mPL of one cue alone and of both cues together ({len(rows)} two-cue photos; median, quartile band)",
                 fontsize=10.5, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.grid(color="#ECEFF1", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        P.save(fig, str(HERE / f"fig_stage1_mpl.{ext}"), dpi=180)


if __name__ == "__main__":
    main()
