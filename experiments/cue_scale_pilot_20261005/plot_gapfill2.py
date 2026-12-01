"""Figure for the second gap-filling level (analyze_gapfill2.py): figures/fig_gapfill2.png/.pdf.

  a  inside the refined blocks: evidence share and area share of the denser half
  b  filtered set before and after refinement: evidence and area
  c  evidence captured at the area of the LLM cues: LLM cues, 7 players, refined players
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_gapfill as PG  # noqa: E402  (activates the environment)
import common as C  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

S = PG.S


def main():
    rows = json.loads((C.RUNS / "analysis_gapfill2.json").read_text(encoding="utf-8"))
    per = json.loads((C.RUNS / "gapfill2_shapley.json").read_text(encoding="utf-8"))
    nb = sum(len(x["dA"]) for x in per.values())
    r = np.array([x["r"] for x in rows])
    S.apply_style(paper=True)
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.9))

    ax = axs[0]
    PG.line(ax, r, rows, "in_ev", S.BLUE, "denser half: share of the block's evidence")
    PG.line(ax, r, rows, "in_area", S.BLUE, "denser half: share of the block's area", ls=":")
    ax.axhline(50, color="#9E9E9E", lw=1.2, ls="--")
    ax.set_ylabel("share of the refined block (%)")
    ax.set_title("a  Inside the refined blocks", loc="left", fontsize=10)

    ax = axs[1]
    PG.line(ax, r, rows, "cov_after", S.PURPLE, "refined: evidence")
    PG.line(ax, r, rows, "area_after", S.PURPLE, "refined: area", ls=":")
    PG.line(ax, r, rows, "cov_before", S.GREEN, "7 players: evidence")
    PG.line(ax, r, rows, "area_before", S.GREEN, "7 players: area", ls=":")
    ax.set_ylabel("share of the photo (%)")
    ax.set_title("b  Filtered set before and after refinement", loc="left", fontsize=10)

    ax = axs[2]
    PG.line(ax, r, rows, "eq_after", S.PURPLE, "attacker-ranked, refined")
    PG.line(ax, r, rows, "eq_before", S.BLUE, "attacker-ranked, 7 players")
    PG.line(ax, r, rows, "eq_llm", S.ORANGE, "LLM cues")
    ax.set_ylabel("share of the photo's evidence (%)")
    ax.set_title("c  Evidence captured at the area of the LLM cues", loc="left", fontsize=10)

    for ax in axs:
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100, 1000])
        ax.set_xticklabels(["1", "10", "100", "1000"])
        ax.minorticks_off()
        ax.set_xlabel("r (km)")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", color="#ECEFF1", lw=0.6)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.text(0.01, -0.03, f"GeoCLIP, {len(per)} photos, {nb} rest blocks split in two (Owen values, 20 sampled contexts, K = 4); "
             "selection and measurement on disjoint seed halves; bands: 95% bootstrap CI over photos.",
             fontsize=8, color="#616161")
    fig.tight_layout()
    S.save(fig, str(C.HERE / "figures" / "fig_gapfill2.png"), dpi=200)
    fig.savefig(C.HERE / "figures" / "fig_gapfill2.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
