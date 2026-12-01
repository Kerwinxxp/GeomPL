"""Figures of the protection step (protect_analyze.py).

  fig_protect.png          a  leakage of the protected regions against epsilon (median and IQR over photos)
                           b  evidence of the photo and of what lies outside the protected regions, by scale
  fig_protect_example.png  one photo through the framework: photo, regions judged sensitive, the regions
                           erased, and three releases (decoy = true place, a place 300 km away, a far anchor)

  python plot_protect.py [key]
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cue_scale_pilot_20261005"))
import common as C  # noqa: E402

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from belief_elicit import plotstyle as S  # noqa: E402
from cue_table import load_table, sensitive_mask  # noqa: E402
from segment import RUNS, original  # noqa: E402

MEAN, MAX, BOUND = S.BLUE, S.ORANGE, "#9E9E9E"


def fig_stats():
    st = json.loads((HERE / "protect_stats.json").read_text(encoding="utf-8"))
    eps, rows = np.array(st["eps"]), list(st["photos"].values())
    S.apply_style(paper=True)
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw=dict(width_ratios=[1.15, 1]))
    ax = axs[0]
    ax.plot(eps, eps, color=BOUND, lw=1.4, ls="--")
    ax.text(eps[-1], eps[-1] * 1.25, "bound: leakage = ε", color="#616161", fontsize=8.5, ha="right", va="bottom")
    for k, col, lab in (("aware_max", MAX, "largest over place pairs"), ("aware_mean", MEAN, "mean over place pairs")):
        M = np.array([r[k] for r in rows])
        ax.fill_between(eps, np.percentile(M, 25, 0), np.percentile(M, 75, 0), color=col, alpha=0.15, lw=0)
        ax.plot(eps, np.median(M, 0), color=col, lw=2.2, label=lab)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("ε (nats / 1000 km)")
    ax.set_ylabel("leakage of the protected regions\n(nats / 1000 km)")
    ax.set_title(f"a  Protected regions: leakage against ε ({len(rows)} photos)", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", title="median, band = IQR over photos", title_fontsize=8)
    ax.grid(color="#ECEFF1", lw=0.6)

    ax = axs[1]
    P = np.array([r["photo"] for r in rows]).sum(0)
    O = np.array([r["outside"] for r in rows]).sum(0)
    x = np.arange(len(C.RADII))
    ax.bar(x - 0.2, P, 0.38, color="#CFD8DC", label="original photo")
    ax.bar(x + 0.2, O, 0.38, color=S.RED, label="outside the protected regions")
    for i in range(len(x)):
        ax.text(x[i] + 0.2, max(O[i], 0) + 0.01 * P.max(), f"{100 * O[i] / P[i]:.0f}%", ha="center", fontsize=8, color=S.INK)
    ax.set_xticks(x)
    ax.set_xticklabels(C.RADII)
    ax.set_xlabel("scale r (km)")
    ax.set_ylabel("evidence for the true place (nats, all photos)")
    ax.set_title("b  Evidence the protection does not touch", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.grid(axis="y", color="#ECEFF1", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    S.save(fig, str(HERE / "fig_protect.png"), dpi=200)


def fig_example(key):
    p = next(q for q in load_table() if q["key"] == key)
    src = RUNS / "protect" / key
    files = json.loads((src / "map.json").read_text(encoding="utf-8"))["files"]
    gps, kind = C.candidates(*p["gps"])
    far = int(np.argmax(C.haversine_km(gps[0], gps)))
    picks = [("decoy = the true place", 0), ("decoy 300 km away", kind.index("ring300")),
             (f"decoy {C.haversine_km(gps[0], gps[far]):,.0f} km away", far)]
    img = np.asarray(Image.open(original(key)).convert("RGB"))
    mask = sensitive_mask(key)
    over = img.astype(float) / 255
    over[mask] = 0.45 * over[mask] + 0.55 * np.array(matplotlib.colors.to_rgb(S.RED))
    names = ", ".join(c["name"] for c in p["cues"] if c["selected"])
    panels = [("photo", img), (f"judged sensitive by the attacker ({100 * mask.mean():.0f}% of the frame)\n{names}", over),
              ("regions erased (no place)", np.asarray(Image.open(src / "erase_s21.png")))]
    panels += [(t, np.asarray(Image.open(src / files[j]))) for t, j in picks]
    fig, axs = plt.subplots(2, 3, figsize=(15, 7.2))
    for ax, (t, im) in zip(axs.ravel(), panels):
        ax.imshow(im)
        ax.set_title(t, fontsize=9.5)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(HERE / "fig_protect_example.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    fig_stats()
    fig_example((sys.argv[1:] or ["181848051"])[0])
