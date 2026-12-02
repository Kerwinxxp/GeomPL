"""Single-panel version of fig_group_weights: whole-image reading only (y = L_all).
Weights and bootstrap intervals read from fit_stats.json (model M4; no refit).

  <uv python 3.12> plot_group_weights_whole.py   -> fig_group_weights_whole.png / .pdf
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
import fit_composition as FC  # noqa: E402,F401  (activates the environment)
from plot_group_weights import panel  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def main():
    stats = json.loads((HERE / "fit_stats.json").read_text(encoding="utf-8"))
    groups, counts = stats["groups"], stats["counts"]
    w = np.exp(stats["params"]["M4"]); b = np.exp(np.array(stats["boots"]["M4"]))
    lo, hi, a = np.percentile(b, 2.5, 0), np.percentile(b, 97.5, 0), float(np.exp(stats["params"]["M1"][0]))
    fig, ax = plt.subplots(figsize=(7.5, 5))
    panel(ax, groups, counts, w, lo, hi, a,
          "Per-category weights of  L_all = Σ_k α_category(k) · L_k\n(150 photos, 95% bootstrap over photos; grey = fewer than 10 cues)")
    fig.tight_layout()
    fig.savefig(HERE / "fig_group_weights_whole.png", dpi=160); fig.savefig(HERE / "fig_group_weights_whole.pdf")


if __name__ == "__main__":
    main()
