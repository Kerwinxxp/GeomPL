"""Figure for the gap-filling analysis (analyze_gapfill.py): fig_gapfill.png/.pdf in ./figures.

  a  coverage at equal area: LLM cues vs attacker-ranked players vs chance
  b  second-pass filter: share of LLM cues and of rest blocks that pass
  c  coverage and area of the filtered set
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

C.activate("streetclip")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from belief_elicit import plotstyle as S  # noqa: E402

LLM, ATT, FILT = S.ORANGE, S.BLUE, S.GREEN


def line(ax, r, rows, key, color, label, ls="-"):
    v = 100 * np.array([x[key] for x in rows])
    ax.fill_between(r, v[:, 1], v[:, 2], color=color, alpha=0.15, lw=0)
    ax.plot(r, v[:, 0], color=color, lw=2, ls=ls, marker="o", ms=3.5, label=label)


def main():
    rows = json.loads((C.RUNS / "analysis_gapfill.json").read_text(encoding="utf-8"))
    n = len(json.loads((C.RUNS / "gapfill_shapley.json").read_text(encoding="utf-8")))
    r = np.array([x["r"] for x in rows])
    S.apply_style(paper=True)
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.9))

    ax = axs[0]
    line(ax, r, rows, "eq_rank", ATT, "attacker-ranked regions, same area")
    line(ax, r, rows, "eq_llm", LLM, "LLM cues")
    ax.plot(r, 100 * np.array([x["cue_area"][0] for x in rows]), color="#9E9E9E", lw=1.2, ls="--",
            label="chance (= share of area)")
    ax.set_ylabel("share of the photo's evidence (%)")
    ax.set_title("a  Evidence captured at the area of the LLM cues", loc="left", fontsize=10)

    ax = axs[1]
    line(ax, r, rows, "pass_cue", LLM, "LLM cues that pass")
    line(ax, r, rows, "pass_block", ATT, "rest blocks that pass")
    ax.set_ylabel("regions denser than the photo's average (%)")
    ax.set_title("b  Second-pass filter", loc="left", fontsize=10)

    ax = axs[2]
    line(ax, r, rows, "cov_all_pass", FILT, "filtered set: evidence")
    line(ax, r, rows, "area_all_pass", FILT, "filtered set: area", ls=":")
    line(ax, r, rows, "cov_llm", LLM, "LLM cues: evidence")
    line(ax, r, rows, "area_llm", LLM, "LLM cues: area", ls=":")
    ax.set_ylabel("share of the photo (%)")
    ax.set_title("c  Evidence and area of the selected set", loc="left", fontsize=10)

    for ax in axs:
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100, 1000])
        ax.set_xticklabels(["1", "10", "100", "1000"])
        ax.minorticks_off()
        ax.set_xlabel("r (km)")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", color="#ECEFF1", lw=0.6)
        ax.legend(frameon=False, fontsize=8, loc="best")
    fig.text(0.01, -0.03, f"GeoCLIP, {n} photos; exact 7-player Shapley (3 LLM cues + 4 blocks of the rest), K = 4 inpaintings; "
             "selection and measurement on disjoint seed halves; bands: 95% bootstrap CI over photos.",
             fontsize=8, color="#616161")
    fig.tight_layout()
    (C.HERE / "figures").mkdir(exist_ok=True)
    S.save(fig, str(C.HERE / "figures" / "fig_gapfill.png"), dpi=200)
    fig.savefig(C.HERE / "figures" / "fig_gapfill.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
