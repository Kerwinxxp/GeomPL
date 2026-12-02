"""One summary figure of the cue-composition line for the user's report (asked 2026-10-26).  No new numbers:
panels are drawn from stage1_stats.json, stage2_stats.json, original_stats.json and reliability_stats.json.

  A  mPL against eps, one cue alone vs both together (65 two-cue photos; plot_mpl_lines.py)
  B  the two true cues of the original photo: each alone, sum, together, Shapley split (analyze_original.py)
  C  composition against the number of cues: slope of the joint field on the sum of single-cue fields, for the
     decoys (eps 10) and the true cues, the latter also after the regression-dilution correction (analyze_stage2.py,
     reliability.py)
  D  the same in mPL terms: joint over the sum of the single-cue mPLs (analyze_stage2.py)

  <uv python 3.12> summary_figure.py   -> fig_summary.png / .pdf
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


def q(X, p, axis=0):
    return np.nanpercentile(X, p, axis)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plotstyle as P
    P.apply_style(paper=True)
    s1 = json.loads((HERE / "stage1_stats.json").read_text(encoding="utf-8"))
    s2 = json.loads((HERE / "stage2_stats.json").read_text(encoding="utf-8"))
    so = json.loads((HERE / "original_stats.json").read_text(encoding="utf-8"))
    sr = {r["key"]: r for r in json.loads((HERE / "reliability_stats.json").read_text(encoding="utf-8"))}
    fig, axs = plt.subplots(2, 2, figsize=(13.5, 9.6))
    (axA, axB), (axC, axD) = axs

    # A ---------------------------------------------------------------------------------------------------
    eps = np.array(s1[0]["eps"], float)
    G = lambda k: np.array([r[k] for r in s1], float)  # noqa: E731
    L1, L2, La, Ls = G("L_1"), G("L_2"), G("L_all"), G("L_sum")
    for name, X, col, ls, band in (("one cue alone (mean of the two)", (L1 + L2) / 2, P.BLUE, "-", True),
                                   ("both cues together (measured)", La, P.RED, "-", True),
                                   ("sum of the two alone, L₁ + L₂", L1 + L2, P.INK, "-", False),
                                   ("if the evidence fields added, L(F₁ + F₂)", Ls, P.ORANGE, "--", False)):
        m = np.median(X, 0)
        if band:
            axA.fill_between(eps, q(X, 25), q(X, 75), color=col, alpha=0.12, lw=0)
        axA.plot(eps, m, color=col, lw=2.4 if band else 1.8, ls=ls, marker="o" if band else None, ms=4.5, label=name)
        axA.annotate(f"{m[-1]:.2f}", (eps[-1], m[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=col)
    axA.set_xlim(-0.3, eps[-1] + 1.0)
    axA.set_xticks(range(0, int(eps[-1]) + 1))
    axA.set_ylim(0, None)
    axA.set_xlabel("ε (nats / 1000 km)", fontsize=10)
    axA.set_ylabel("mPL of the release (nats / 1000 km)", fontsize=10)
    axA.set_title("A  Mechanism: one decoy cue vs two together (65 two-cue photos; median, quartile band)", fontsize=10, loc="left")
    axA.legend(frameon=False, fontsize=8.5, loc="lower right")

    # B ---------------------------------------------------------------------------------------------------
    k = "kept"
    g = lambda key: np.array([r[k][key] for r in so])  # noqa: E731
    nl = chr(10)
    bars = [("cue i" + nl + "alone", g("L_i"), P.BLUE), ("cue j" + nl + "alone", g("L_j"), P.BLUE),
            ("sum" + nl + "L_i + L_j", g("L_i") + g("L_j"), P.INK),
            ("if fields added" + nl + "L(E_i + E_j)", g("L_S"), P.ORANGE), ("both together" + nl + "L_ij", g("L_ij"), P.RED),
            ("Shapley" + nl + "φ_i", g("L_phi_i"), P.PURPLE), ("Shapley" + nl + "φ_j", g("L_phi_j"), P.PURPLE)]
    for i, (nm, X, col) in enumerate(bars):
        m = np.median(X)
        axB.bar(i, m, color=col, alpha=0.8, width=0.62)
        axB.errorbar(i, m, yerr=[[m - q(X, 25)], [q(X, 75) - m]], color=P.INK, capsize=3, lw=1)
        axB.text(i, q(X, 75) + 0.15, f"{m:.2f}", ha="center", fontsize=9, color=col)
    axB.set_xticks(range(len(bars)))
    axB.set_xticklabels([b[0] for b in bars], fontsize=8.5)
    axB.set_ylabel("evidence of the true cues, L (nats / 1000 km)", fontsize=10)
    axB.set_title("B  Original photo: the two true cues (65 photos, other regions kept; median, quartiles)", fontsize=10, loc="left")

    # C, D ------------------------------------------------------------------------------------------------
    ns = np.array([r["decoys"]["n"] for r in s2])
    i10 = s2[0]["decoys"]["eps"].index(10)
    xs = np.array([2, 3, 4, 5])
    series_C = [("mechanism's decoys, ε 10", np.array([r["decoys"]["slope"][i10] for r in s2]), P.RED, "-"),
                ("true cues of the original (naive)", np.array([r["true"]["slope"] for r in s2]), P.BLUE, "-"),
                ("true cues, dilution-corrected (b_IV)", np.array([sr[r["key"]]["b_iv"] for r in s2]), P.BLUE, "--")]
    series_D = [("mechanism's decoys, ε 10", np.array([r["decoys"]["ratio_sumk"][i10] for r in s2]), P.RED, "-"),
                ("true cues of the original", np.array([r["true"]["ratio_sumk"] for r in s2]), P.BLUE, "-")]
    for ax, series, ylabel, title in ((axC, series_C, "slope: joint field on the sum of single-cue fields",
                                       "C  Composition against the number of cues (150 photos: 65 / 66 / 14 / 5)"),
                                      (axD, series_D, "L_joint / Σ_k L_k  (joint mPL over the sum of single-cue mPLs)",
                                       "D  The same in mPL terms: how much the per-cue sum over-states the joint")):
        for name, v, col, ls in series:
            m = np.array([np.median(v[ns == n]) for n in xs])
            lo, hi = np.array([q(v[ns == n], 25) for n in xs]), np.array([q(v[ns == n], 75) for n in xs])
            if ls == "-":
                ax.fill_between(xs, lo, hi, color=col, alpha=0.1, lw=0)
            ax.plot(xs, m, color=col, ls=ls, lw=2.2, marker="o", ms=5, label=name)
        ax.axhline(1, color=P.INK, lw=1.1, ls=":")
        ax.annotate("additive (= 1)", (5, 1), xytext=(0, -12), textcoords="offset points", ha="right", fontsize=9, color=P.INK)
        ax.set_xticks(xs)
        ax.set_xlabel("number of sensitive cues in the photo", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_title(title, fontsize=10, loc="left")
        ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    for ax in axs.ravel():
        ax.grid(color="#ECEFF1", lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle("How leakage composes over cues: one cue against several (frozen GeoCLIP attacker, loc200 run)",
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        P.save(fig, str(HERE / f"fig_summary.{ext}"), dpi=180)


if __name__ == "__main__":
    main()
