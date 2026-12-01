"""Statistics figure of the cue table (build_cue_table.py): cue_extract/cue_table_v1/fig_stats.png/.pdf.

  a  cues per category: measured by the attacker, and kept in the table
  b  photos by number of cues in the table
  c  measured cues by number of scales at which they pass the filter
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

OUT = C.ROOT / "cue_extract/cue_table_v1"
KEPT, ALL = S.BLUE, "#CFD8DC"


def main():
    st = json.loads((OUT / "stats.json").read_text(encoding="utf-8"))
    S.apply_style(paper=True)
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.9), gridspec_kw=dict(width_ratios=[1.5, 0.8, 1.1]))

    ax = axs[0]
    cats = list(st["by_category"])[::-1]
    y = np.arange(len(cats))
    meas = [st["by_category"][c]["measured"] for c in cats]
    kept = [st["by_category"][c]["selected"] for c in cats]
    ax.barh(y, meas, color=ALL, height=0.62, label="measured by the attacker")
    ax.barh(y, kept, color=KEPT, height=0.62, label="kept in the cue table")
    for i, (m, k) in enumerate(zip(meas, kept)):
        ax.text(m + 0.5, i, f"{k} / {m}", va="center", fontsize=8, color=S.INK)
    ax.set_yticks(y)
    ax.set_yticklabels(cats, fontsize=8.5)
    ax.set_xlim(0, max(meas) + 6)
    ax.set_xlabel("cues")
    ax.set_title(f"a  Cue categories ({st['selected']} of {st['measured']} cues kept)", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    ax = axs[1]
    n = [st["selected_per_photo"].get(str(k), 0) for k in range(4)]
    ax.bar(range(4), n, color=KEPT, width=0.62)
    for k, v in enumerate(n):
        ax.text(k, v + 0.4, str(v), ha="center", fontsize=8.5, color=S.INK)
    ax.set_xticks(range(4))
    ax.set_xlabel("cues in the table")
    ax.set_ylabel("photos")
    ax.set_title(f"b  Cues per photo ({st['n_photos']} photos)", loc="left", fontsize=10)

    ax = axs[2]
    n = [st["scales_passed"].get(str(k), 0) for k in range(9)]
    ax.bar(range(9), n, color=[KEPT if k >= 5 else ALL for k in range(9)], width=0.72)
    for k, v in enumerate(n):
        ax.text(k, v + 0.5, str(v), ha="center", fontsize=8.5, color=S.INK)
    ax.axvline(4.5, color="#9E9E9E", lw=1.2, ls="--")
    ax.text(4.6, max(n) * 0.9, "kept: 5 or more", fontsize=8, color="#616161")
    ax.set_xticks(range(9))
    ax.set_xlabel("scales (of 8) at which the cue is\ndenser than the photo's average")
    ax.set_ylabel("measured cues")
    ax.set_title("c  How clearly cues pass", loc="left", fontsize=10)

    for ax in axs:
        ax.grid(axis="x" if ax is axs[0] else "y", color="#ECEFF1", lw=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout()
    S.save(fig, str(OUT / "fig_stats.png"), dpi=200)
    fig.savefig(OUT / "fig_stats.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
