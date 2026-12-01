"""Figures for the report: one photo through the whole framework, and the summary over all photos.

The example photo is the running example of the proposal deck (key 158307292), chosen before these results.
Everything is read from files that already exist (cue table, protection renders and scores, learned_stats*.json);
the attacker's prior is the marginal prior of learned_attacker.py (option mprior), the decoy set is the photo's
215 candidates.

  fig_walk_0_overview.png   the four steps on one slide
  fig_walk_1_extract.png    step 1: players, their evidence, the sensitive regions
  fig_walk_2_noise.png      step 2: where the decoy place falls for three eps, and three releases
  fig_walk_3_mpl.png        steps 3-4: GeoCLIP's belief, one pair of places worked out, mPL against eps
  fig_summary_learned.png   all photos: trust and mPL against eps under the three settings

  python plot_walkthrough.py [key]
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cue_scale_pilot_20261005"))
import common as C  # noqa: E402

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from belief_elicit import plotstyle as S  # noqa: E402
from cue_table import load_table, sensitive_mask  # noqa: E402
from players import load_players  # noqa: E402
from protect_model_read import TAU, mechanism  # noqa: E402
from segment import RUNS, original  # noqa: E402

RADII = ["1", "3", "10", "30", "100", "300", "1000", "3000"]
GROUP_COL = {"sky": "#64B5F6", "vegetation": "#66BB6A", "terrain and water": "#A1887F",
             "buildings and structures": "#FFA726", "ground and roads": "#BDBDBD", "signs and street objects": "#AB47BC",
             "vehicles": "#26C6DA", "people and animals": "#EC407A", "indoor and objects": "#D4E157", "other": "#78909C"}
SHORT = {"terrain and water": "terrain, water", "buildings and structures": "buildings", "ground and roads": "ground, roads",
         "signs and street objects": "signs, street objects", "people and animals": "people, animals",
         "indoor and objects": "indoor objects"}
BINS = [(-1, 3.5, "within 3 km"), (3.5, 35, "3-30 km"), (35, 350, "30-300 km"), (350, 3500, "300-3000 km"),
        (3500, 1e9, "beyond 3000 km")]
EPS3 = [(0.5, "#90CAF9"), (2, "#1E88E5"), (10, "#0D47A1")]
XMAX = 20
MUTED = "#616161"


class Photo:
    def __init__(self, key):
        self.key = key
        self.p = next(q for q in load_table() if q["key"] == key)
        self.img = np.asarray(Image.open(original(key)).convert("RGB"))
        self.lab, self.names = load_players(key)
        self.mask = sensitive_mask(key)
        z = np.load(RUNS / "protect_scores" / f"{key}.npz")
        lp = {f: C.logsoftmax(s / TAU) for f, s in zip(z["files"], z["scores"])}
        self.kind = z["kind"].tolist()
        self.files = z["release"].tolist()
        self.D = C.pairwise_km(z["gps"])
        self.gps = z["gps"]
        self.rel = np.stack([lp[f] for f in self.files])
        anc = np.flatnonzero(z["kind"] == "anchor")
        m = self.rel[anc].max(0)
        self.lq0 = m + np.log(np.exp(self.rel[anc] - m).mean(0))            # marginal prior
        self.lorig = lp["original.png"]
        self.near, self.mid, self.far = 0, self.kind.index("ring300"), int(np.argmax(self.D[0]))
        st = json.loads((HERE / "learned_stats_mprior.json").read_text(encoding="utf-8"))
        self.eps, self.st = np.array(st["eps"]), st["photos"][key]
        self.beta_all = np.array(st["beta_all"])

    def release(self, j):
        return np.asarray(Image.open(RUNS / "protect" / self.key / self.files[j]).convert("RGB"))

    def overlay(self):
        over = self.img.astype(float) / 255
        over[self.mask] = 0.45 * over[self.mask] + 0.55 * np.array(matplotlib.colors.to_rgb(S.RED))
        return over

    def binned(self, w):
        d = self.D[0]
        return np.array([w[(d > lo) & (d <= hi)].sum() for lo, hi, _ in BINS])


def show(ax, im, title, fs=9.5):
    ax.imshow(im)
    ax.set_title(title, fontsize=fs)
    ax.axis("off")


def grid(ax, axis="y"):
    ax.grid(axis=axis, color="#ECEFF1", lw=0.6)
    ax.set_axisbelow(True)


def fig_extract(P):
    fig, axs = plt.subplots(1, 4, figsize=(14.5, 6.2), gridspec_kw=dict(width_ratios=[0.78, 0.78, 1.5, 0.78]))
    show(axs[0], P.img, "a  The photo")
    over = P.img.astype(float) / 255
    for j, n in enumerate(P.names):
        m = P.lab == j
        over[m] = 0.4 * over[m] + 0.6 * np.array(matplotlib.colors.to_rgb(GROUP_COL[n]))
    axs[1].imshow(over)
    axs[1].contour(P.lab, levels=np.arange(len(P.names)) + 0.5, colors="white", linewidths=0.6)
    h, w = P.lab.shape
    for j, n in enumerate(P.names):
        m = P.lab == j
        comp, k = ndi.label(m)
        big = comp == 1 + np.argmax(ndi.sum(m, comp, range(1, k + 1)))
        yy, xx = np.unravel_index(np.argmax(ndi.distance_transform_edt(big)), big.shape)
        axs[1].text(np.clip(xx, 0.2 * w, 0.8 * w), np.clip(yy, 0.04 * h, 0.96 * h), SHORT.get(n, n), fontsize=7.5,
                    ha="center", va="center", color="white", bbox=dict(boxstyle="round,pad=0.2", fc="black", ec="none", alpha=0.7))
    axs[1].set_title("b  Cut into regions\n(fixed vocabulary + SAM 3, merged by group)", fontsize=9.5)
    axs[1].axis("off")

    ax = axs[2]
    cues = P.p["cues"]
    tot = np.array([P.p["photo_evidence_nats"][r] for r in RADII])
    share = np.array([np.mean([c["evidence_nats"][r] / t for r, t in zip(RADII, tot) if t > 0]) for c in cues]) * 100
    area = np.array([c["area"] for c in cues]) * 100
    y = np.arange(len(cues))[::-1]
    ax.barh(y + 0.19, area, 0.36, color="#CFD8DC", label="share of the photo's area")
    ax.barh(y - 0.19, np.clip(share, 0, None), 0.36, color=S.BLUE, label="share of the photo's location evidence\n(GeoCLIP, Shapley, mean over 8 scales)")
    for yy, c, s_, a in zip(y, cues, share, area):
        ax.text(max(s_, a, 0) + 1.5, yy, f"above average at {c['scales_passed']} of 8 scales", fontsize=8, va="center",
                color=S.RED if c["selected"] else MUTED, fontweight="bold" if c["selected"] else "normal")
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT.get(c["name"], c["name"]) for c in cues], fontsize=9)
    for t, c in zip(ax.get_yticklabels(), cues):
        t.set_color(S.RED if c["selected"] else S.INK)
    ax.set_xlim(0, max(share.max(), area.max()) * 1.75)
    ax.set_xlabel("% of the photo")
    ax.set_title("c  How much each region tells the attacker\nrule: evidence per area above average at 5+ scales", fontsize=9.5, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=1)
    grid(ax, "x")
    show(axs[3], P.overlay(), f"d  Sensitive regions ({100 * P.mask.mean():.0f}% of the frame)\n= what the protection redraws")
    fig.suptitle("Step 1  Which regions are sensitive: decided by the attacker's own belief, not by a language model",
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    S.save(fig, str(HERE / "fig_walk_1_extract.png"), dpi=170)


def fig_noise(P):
    fig, axs = plt.subplots(1, 5, figsize=(16.5, 5.9), gridspec_kw=dict(width_ratios=[1.55, 1, 1, 1, 1]))
    ax = axs[0]
    x = np.arange(len(BINS))
    for i, (e, col) in enumerate(EPS3):
        w = 100 * P.binned(mechanism(P.D, e)[0])
        ax.bar(x + (i - 1) * 0.27, w, 0.25, color=col, label=f"ε = {e}")
        for xx, v in zip(x + (i - 1) * 0.27, w):
            ax.text(xx, v + 1.2, f"{v:.0f}", ha="center", fontsize=7.5, color=MUTED)
    ax.set_xticks(x)
    ax.set_xticklabels([b[2].replace(" ", "\n", 1) for b in BINS], fontsize=8.5)
    ax.set_xlabel("distance of the decoy place from the true place")
    ax.set_ylabel("probability of drawing a decoy there (%)")
    ax.set_ylim(0, 100)
    ax.set_title("a  The noise: a decoy place L′ is drawn,\nP(L′ | true place) ∝ exp(−ε · distance / 2)", fontsize=9.5, loc="left")
    ax.legend(frameon=False, fontsize=9, title="small ε = more noise", title_fontsize=8.5, loc="upper center")
    grid(ax)
    blank = P.img.copy()
    blank[P.mask] = 127
    show(axs[1], blank, "b  Sensitive regions removed\n(to be redrawn)")
    for ax, j, t in zip(axs[2:], (P.near, P.mid, P.far), ("c  Redrawn as at the true place", "d  Redrawn as at a place\n{:,.0f} km away",
                                                          "e  Redrawn as at a place\n{:,.0f} km away")):
        show(ax, P.release(j), t.format(P.D[0, j]))
    fig.suptitle("Step 2  Adding noise: the sensitive regions are redrawn to look like the decoy place "
                 "(SD 1.5 inpainting guided by public photos taken near L′)", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    S.save(fig, str(HERE / "fig_walk_2_noise.png"), dpi=170)


def belief_panel(ax, P, small=False):
    rows = [("prior (regions carry no place)", P.lq0, "#B0BEC5"), (f"release, decoy {P.D[0, P.far]:,.0f} km away", P.rel[P.far], "#FFB74D"),
            ("release, decoy = true place", P.rel[P.near], S.RED), ("original photo", P.lorig, "#455A64")]
    if small:
        rows = [rows[0], rows[2]]
    x = np.arange(len(BINS))
    wd = 0.8 / len(rows)
    for i, (lab, lq, col) in enumerate(rows):
        v = 100 * P.binned(np.exp(lq))
        ax.bar(x + (i - (len(rows) - 1) / 2) * wd, v, wd * 0.92, color=col, label=lab)
        if not small:
            for xx, vv in zip(x + (i - (len(rows) - 1) / 2) * wd, v):
                ax.text(xx, vv + 1.2, f"{vv:.0f}", ha="center", fontsize=7, color=MUTED)
    ax.set_xticks(x)
    ax.set_xticklabels([b[2].replace(" ", "\n", 1) for b in BINS], fontsize=7.5 if small else 8.5)
    ax.set_ylim(0, 100 if small else 108)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("GeoCLIP's belief (%)")
    ax.legend(frameon=False, fontsize=7.5 if small else 8, loc="upper center" if small else "center",
              bbox_to_anchor=(0.5, 1.0) if small else (0.5, 0.62))
    grid(ax)


def mpl_panel(ax, P, small=False):
    e, st = P.eps, P.st
    top = max(st["orig_mean"], max(st["face_mean"])) * 1.2
    i = int(np.argmin(np.abs(e - XMAX)))
    fs = 7.5 if small else 8.5
    ax.plot(e, e, color="#9E9E9E", lw=1.4, ls="--")
    ax.axhline(st["orig_mean"], color="#455A64", lw=1.6, ls=":")
    ax.plot(e, st["face_mean"], color=S.RED, lw=2.2)
    ax.plot(e, st["mean"], color=S.BLUE, lw=2.2)
    ax.text(XMAX, st["orig_mean"] + 0.02 * top, "unprotected photo", color="#455A64", fontsize=fs, ha="right", va="bottom")
    ax.text(XMAX, st["face_mean"][i] + 0.02 * top, "release read at face value", color=S.RED, fontsize=fs, ha="right", va="bottom")
    ax.text(XMAX, st["mean"][i] - 0.03 * top, "attacker trained on releases", color=S.BLUE, fontsize=fs, ha="right", va="top")
    ax.text(0.42 * top, 0.5 * top, "mPL = ε", color="#757575", fontsize=fs, ha="left", va="center")
    ax.set_xlim(0, XMAX)
    ax.set_ylim(0, top)
    ax.set_xlabel("ε (nats / 1000 km)")
    ax.set_ylabel("mPL, mean over place pairs\n(nats / 1000 km)")
    grid(ax, "both")


def fig_mpl(P):
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.9), gridspec_kw=dict(width_ratios=[1.45, 1.05, 1, 1.2]))
    belief_panel(axs[0], P)
    axs[0].set_xlabel("candidate places, by distance from the true place (215 in all)")
    axs[0].set_title("a  Step 3: each image goes into GeoCLIP,\nwhich returns a belief over 215 candidate places", fontsize=9.5, loc="left")

    ax = axs[1]
    a, b = 0, P.mid
    d = P.D[a, b] / 1000
    odds = [P.lq0[a] - P.lq0[b], P.rel[P.far][a] - P.rel[P.far][b], P.rel[P.near][a] - P.rel[P.near][b]]
    cols = ["#B0BEC5", "#FFB74D", S.RED]
    labs = ["prior", "release,\nfar decoy", "release,\ndecoy = true"]
    ax.bar(range(3), odds, 0.6, color=cols)
    ax.axhline(0, color="#9E9E9E", lw=0.8)
    span = max(abs(min(odds)), abs(max(odds)))
    for i, v in enumerate(odds):
        ax.text(i, v + (0.04 * span if v >= 0 else -0.04 * span), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    for i in (1, 2):
        ax.text(i, min(odds + [0]) - 0.3 * span, f"shift {odds[i] - odds[0]:+.2f}\nmPL = {abs(odds[i] - odds[0]) / d:.1f}", ha="center",
                va="center", fontsize=8.5, color=S.INK, bbox=dict(boxstyle="round,pad=0.3", fc="#F5F5F5", ec="none"))
    ax.set_ylim(min(odds + [0]) - 0.55 * span, max(odds + [0]) + 0.2 * span)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labs, fontsize=8.5)
    ax.set_ylabel(f"log-odds: true place against a place {1000 * d:.0f} km away")
    ax.set_title(f"b  Step 4, one pair of places:\nmPL = |shift of the log-odds| / distance ({d:.2f} × 1000 km)", fontsize=9.5, loc="left")
    grid(ax)

    ax = axs[2]
    ax.plot(P.eps, P.beta_all, color=S.BLUE, lw=2.2)
    ax.axhline(1, color=S.RED, lw=1.6, ls="--")
    ax.text(XMAX, 1.02, "face value: believe the redrawn regions fully", color=S.RED, fontsize=8, ha="right", va="bottom")
    ax.text(XMAX, P.beta_all[np.argmin(np.abs(P.eps - XMAX))] - 0.05, "learned from releases", color=S.BLUE, fontsize=8, ha="right", va="top")
    ax.set_xlim(0, XMAX)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("ε (nats / 1000 km)")
    ax.set_ylabel("trust in the redrawn regions, β")
    ax.set_title("c  The trained attacker discounts the shift:\nmPL = β(ε) × |shift| / distance", fontsize=9.5, loc="left")
    grid(ax, "both")

    mpl_panel(axs[3], P)
    axs[3].set_title("d  This photo: all pairs of places, averaged over\nthe decoys the mechanism draws at each ε", fontsize=9.5, loc="left")
    fig.suptitle("Steps 3-4  From the model's output to mPL: prior belief → belief on the release → shift of the log-odds per 1000 km",
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    S.save(fig, str(HERE / "fig_walk_3_mpl.png"), dpi=170)


def fig_overview(P):
    fig, axs = plt.subplots(1, 5, figsize=(17, 5.4), gridspec_kw=dict(width_ratios=[0.8, 0.8, 0.8, 1.25, 1.25]))
    show(axs[0], P.img, "photo", 9)
    show(axs[1], P.overlay(), f"sensitive regions ({100 * P.mask.mean():.0f}% of frame)", 9)
    show(axs[2], P.release(P.mid), f"release: redrawn as at a decoy\nplace {P.D[0, P.mid]:,.0f} km away", 9)
    belief_panel(axs[3], P, small=True)
    axs[3].set_xlabel("candidate places, by distance from the true place", fontsize=8.5)
    axs[3].set_title("GeoCLIP's belief over 215 places", fontsize=9)
    mpl_panel(axs[4], P, small=True)
    axs[4].set_title("mPL of this photo against ε", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.84), w_pad=3.0)
    heads = ["1  Extract\nregions the attacker relies on", "2  Add noise\ndecoy place, then redraw",
             "3  Attack\nprior belief vs belief on the release", "4  Measure\nmPL = |shift of log-odds| / distance"]
    spans = [(axs[0], axs[1]), (axs[2], axs[2]), (axs[3], axs[3]), (axs[4], axs[4])]
    for hd, (l, r) in zip(heads, spans):
        x0, x1 = l.get_position().x0, r.get_position().x1
        fig.text((x0 + x1) / 2, 0.93, hd, ha="center", va="center", fontsize=10.5, fontweight="bold", linespacing=1.5)
        fig.add_artist(plt.Line2D([x0, x1], [0.875, 0.875], color="#455A64", lw=1.5))
    for l, r in ((axs[1], axs[2]), (axs[2], axs[3]), (axs[3], axs[4])):
        x = (l.get_position().x1 + r.get_position().x0) / 2
        fig.text(x - (0.012 if r is not axs[2] else 0), 0.93, "→", ha="center", va="center", fontsize=18, color="#455A64")
    S.save(fig, str(HERE / "fig_walk_0_overview.png"), dpi=170)


def fig_summary():
    sets = [("", "prior = erase render", S.ORANGE), ("_mprior", "prior = marginal over releases", S.BLUE),
            ("_anchors_mprior", "… and decoys from fixed anchors only", "#0D47A1")]
    st = {t: json.loads((HERE / f"learned_stats{t}.json").read_text(encoding="utf-8")) for t, _, _ in sets}
    eps = np.array(st[""]["eps"])
    G = lambda t, q: np.array([r[q] for r in st[t]["photos"].values()])  # noqa: E731
    n = len(st[""]["photos"])
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.7))
    ax = axs[0]
    ax.axhline(1, color=S.RED, lw=1.6, ls="--", label="face value (untrained GeoCLIP)")
    for t, lab, col in sets:
        ax.fill_between(eps, st[t]["beta_lo"], st[t]["beta_hi"], color=col, alpha=0.13, lw=0)
        ax.plot(eps, st[t]["beta_all"], color=col, lw=2.2, label="trained, " + lab)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("trust in the redrawn regions, β")
    ax.set_title("a  What the attacker learns from releases", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8, loc="lower right", ncol=1)

    ax = axs[1]
    ax.plot(eps, eps, color="#9E9E9E", lw=1.4, ls="--", label="mPL = ε")
    ax.plot(eps, np.median(G("_mprior", "face_mean"), 0), color=S.RED, lw=2.2, label="read at face value")
    for t, lab, col in sets:
        ax.plot(eps, np.median(G(t, "mean"), 0), color=col, lw=2.2, label="trained, " + lab)
    ax.set_ylim(0, 5)
    ax.set_ylabel("mPL, mean over place pairs (nats / 1000 km)\nmedian over photos")
    ax.set_title("b  mPL of the protected photo", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8, loc="upper right")

    ax = axs[2]
    ax.plot(eps, 100 * np.mean(G("_mprior", "face_mean") <= eps, 0), color=S.RED, lw=2.2, label="read at face value")
    for t, lab, col in sets:
        ax.plot(eps, 100 * np.mean(G(t, "mean") <= eps, 0), color=col, lw=2.2, label="trained, " + lab)
    ax.set_ylim(0, 102)
    ax.set_ylabel("photos whose mean mPL is at most ε (%)")
    ax.set_title("c  Photos that meet the budget ε", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    for ax in axs:
        ax.set_xlim(0, XMAX)
        ax.set_xlabel("ε (nats / 1000 km)")
        grid(ax, "both")
    fig.suptitle(f"All {n} photos, held-out: read at face value mPL does not move with ε; "
                 "an attacker trained on releases gives an mPL that rises with ε", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    S.save(fig, str(HERE / "fig_summary_learned.png"), dpi=170)


if __name__ == "__main__":
    S.apply_style(paper=True)
    P = Photo((sys.argv[1:] or ["158307292"])[0])
    fig_overview(P)
    fig_extract(P)
    fig_noise(P)
    fig_mpl(P)
    fig_summary()
