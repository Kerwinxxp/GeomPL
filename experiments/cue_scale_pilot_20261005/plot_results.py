"""Figures for the GeoCLIP multiscale cue-leakage run (48 images, 144 cues).

Reads RUNS/analysis.json, RUNS/resolution.json, the GeoCLIP score tables and the masks; writes
figures/<name>.png and .pdf in this folder.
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
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

import analyze as A  # noqa: E402
from belief_elicit import plotstyle as S  # noqa: E402

OUT = C.HERE / "figures"
R = np.array(C.RADII)
TAU = 1.33
CUE, NULL, GRAYFILL = S.BLUE, "#90A4AE", S.ORANGE
CMAP = "RdBu_r"                      # diverging: blue = points away from truth, red = towards truth
CATS = ["environment", "commercial/cultural", "architecture", "landmarks/buildings",
        "text/signage", "road/infrastructure", "vehicles/license plates"]
CASES = ["191259820", "244035501", "276477189", "159969431"]


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    S.save(fig, str(OUT / f"{name}.png"), dpi=200)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def log_r_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(R)
    ax.set_xticklabels([f"{r:g}" for r in R])
    ax.minorticks_off()
    ax.set_xlabel("distance r from the true location (km)")
    ax.grid(axis="y", color="#ECEFF1", lw=0.8)


def label_end(ax, x, y, text, color=S.INK, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center",
                fontsize=9.5, color=color)


# ---------------------------------------------------------------------------------------------
def fig_resolution():
    d = json.loads((C.RUNS / "resolution.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for name, col, lab in (("true", CUE, "right photo"), ("shuffled", NULL, "another photo (prior only)")):
        a = np.array(d[name])                       # (100 photos, 8 radii, 8 bearings)
        win = (a > 0).mean(axis=(0, 2))
        ax.plot(R, 100 * win, "-o", color=col, ms=5, lw=2)
        label_end(ax, R[-1], 100 * win[-1], lab, dy=-2 if name == "true" else 2)
    ax.axhline(50, color=S.INK, lw=0.8, ls=":")
    ax.text(1.05, 51.5, "chance", fontsize=9, color="#616161")
    log_r_axis(ax)
    ax.set_ylim(40, 100)
    ax.set_xlim(0.8, 3000 * 9)
    ax.set_ylabel("truth beats ring point (%)")
    ax.set_title("GeoCLIP resolves 1–10 km from image content", loc="left")
    save(fig, "fig1_resolution")


def fig_evidence(rows):
    ctx = np.abs([r["P"]["ctx"] for r in rows])
    nul = np.abs([r["P"]["null"] for r in rows])
    lc = np.array([r["lam"]["ctx"] for r in rows])
    ln = np.array([r["lam"]["null"] for r in rows])
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, (a, b), ylab, title in (
            (axs[0], (ctx, nul), "|P(r)|  (nats)", "a  Evidence about scale r"),
            (axs[1], (lc, ln), f"λ(r)  ({S.UNIT})", "b  mPL over pairs with d ≥ r")):
        for arr, col, lab in ((a, CUE, "cue region"), (b, NULL, "equal-area null")):
            med = np.median(arr, 0)
            ax.fill_between(R, np.percentile(arr, 25, 0), np.percentile(arr, 75, 0), color=col, alpha=0.18, lw=0)
            ax.plot(R, med, "-o", color=col, ms=4.5, lw=2)
            label_end(ax, R[-1], med[-1], lab)
        log_r_axis(ax)
        ax.set_xlim(0.8, 3000 * 9)
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left")
    axs[1].set_yscale("log")
    fig.suptitle("144 cues, 48 photos: median and interquartile range", x=0.01, ha="left", fontsize=10,
                 color="#616161", y=0.01, va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig2_evidence_vs_null")


def fig_stability(rows):
    m = R <= 100
    sc = lambda p: float(np.mean(np.asarray(p)[m]))  # noqa: E731
    s1 = np.concatenate([[sc(r["P_single"][s]) for r in rows] for s in range(4)])
    s2 = np.concatenate([[sc(r["P_single"][s + 4]) for r in rows] for s in range(4)])
    hA = np.array([sc(r["P_halfA"]) for r in rows])
    hB = np.array([sc(r["P_halfB"]) for r in rows])
    by = {}
    for r in rows:
        by.setdefault(r["key"], []).append(r)
    top_single = np.mean([np.argmax([sc(c["P_single"][s]) for c in v]) == np.argmax([sc(c["P_single"][s + 4]) for c in v])
                          for v in by.values() for s in range(4)])
    top_marg = np.mean([np.argmax([sc(c["P_halfA"]) for c in v]) == np.argmax([sc(c["P_halfB"]) for c in v])
                        for v in by.values()])
    lim = (-1.2, 3.2)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.7), gridspec_kw=dict(width_ratios=[1, 1, 0.7]))
    for ax, (x, y), title in ((axs[0], (s1, s2), "a  one inpainting vs another"),
                              (axs[1], (hA, hB), "b  K=4 marginal vs another K=4")):
        ax.plot(lim, lim, color="#BDBDBD", lw=1, zorder=0)
        ax.scatter(x, y, s=12, color=CUE, alpha=0.55, lw=0)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        ax.set_xlabel("removal 1: mean P(r ≤ 100 km)  (nats)")
        ax.set_ylabel("removal 2  (nats)")
        ax.set_title(title, loc="left")
        ax.text(0.04, 0.93, f"r = {np.corrcoef(x, y)[0, 1]:.2f}", transform=ax.transAxes, fontsize=10)
    ax = axs[2]
    vals = [100 * top_single, 100 * top_marg]
    ax.bar([0, 1], vals, width=0.55, color=[NULL, CUE])
    for i, v in enumerate(vals):
        ax.text(i, v + 2, f"{v:.0f}%", ha="center", fontsize=10)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["single", "K=4"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("same top cue in the photo (%)")
    ax.set_title("c  ranking agreement", loc="left")
    fig.tight_layout()
    save(fig, "fig3_stability")


def fig_operator(rows):
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    series = [("P", "ctx", CUE, "-", "inpaint, cue"), ("P", "null", CUE, "--", "inpaint, null"),
              ("P_gray", "ctx", GRAYFILL, "-", "gray fill, cue"), ("P_gray", "null", GRAYFILL, "--", "gray fill, null")]
    ends = []
    for key, n, col, ls, lab in series:
        med = np.median([r[key][n] for r in rows], 0)
        ax.plot(R, med, ls, color=col, lw=2, marker="o", ms=4)
        ends.append([med[-1], lab])
    ends.sort()
    for i in range(1, len(ends)):                   # keep end labels apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.06)
    for y, lab in ends:
        label_end(ax, R[-1], y, lab)
    ax.axhline(0, color=S.INK, lw=0.6)
    log_r_axis(ax)
    ax.set_xlim(0.8, 3000 * 12)
    ax.set_ylabel("median signed P(r)  (nats)")
    ax.set_title("Gray fill moves belief as much on a null as on a cue", loc="left", fontsize=11)
    save(fig, "fig4_removal_operator")


def fig_categories(rows):
    nul = np.median([r["P"]["null"] for r in rows], 0)
    fig, axs = plt.subplots(2, 4, figsize=(12, 5.6), sharex=True, sharey=True)
    for ax, cat in zip(axs.flat, CATS):
        v = np.array([r["P"]["ctx"] for r in rows if r["category"] == cat])
        for line in v:
            ax.plot(R, line, color=CUE, alpha=0.18, lw=0.8)
        ax.plot(R, np.median(v, 0), "-o", color=CUE, lw=2.2, ms=4)
        ax.plot(R, nul, "--", color=NULL, lw=1.5)
        ax.axhline(0, color=S.INK, lw=0.5)
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100, 1000])
        ax.set_xticklabels(["1", "10", "100", "1000"])
        ax.minorticks_off()
        ax.set_ylim(-1.5, 2.5)
        ax.set_title(f"{cat}  (n={len(v)})", loc="left", fontsize=10.5)
        ax.grid(axis="y", color="#ECEFF1", lw=0.8)
    ax = axs.flat[-1]
    ax.axis("off")
    ax.plot([], [], "-o", color=CUE, lw=2.2, ms=4, label="median cue")
    ax.plot([], [], color=CUE, alpha=0.35, lw=0.8, label="single cue")
    ax.plot([], [], "--", color=NULL, lw=1.5, label="median null (all)")
    ax.legend(loc="center", frameon=False, fontsize=10)
    for ax in axs[:, 0]:
        ax.set_ylabel("signed P(r)  (nats)")
    for ax in axs[1, :3]:
        ax.set_xlabel("r (km)")
    axs[0, 3].set_xlabel("r (km)")
    axs[0, 3].xaxis.set_tick_params(labelbottom=True)
    fig.suptitle("In-context evidence profile by cue category (axis clipped to −1.5 … 2.5)", x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "fig5_category_profiles")


def fine_share(r):
    a = np.abs(np.array(r["P"]["ctx"]))
    return a[R <= 30].mean() / max(1e-9, a.mean())


def fig_fine_share(rows):
    by = {c: [fine_share(r) for r in rows if r["category"] == c] for c in CATS}
    order = sorted(CATS, key=lambda c: np.median(by[c]))
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    rng = np.random.default_rng(0)
    for i, c in enumerate(order):
        v = np.array(by[c])
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=14, color=CUE, alpha=0.5, lw=0)
        ax.plot([i - 0.28, i + 0.28], [np.median(v)] * 2, color=S.INK, lw=2.2)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{c.replace('/', '/\n')}\n(n={len(by[c])})" for c in order], fontsize=8.5)
    ax.set_ylabel("share of |evidence| at r ≤ 30 km")
    ax.set_ylim(0, 1.6)
    env = by["environment"]
    obj = by["landmarks/buildings"] + by["architecture"] + by["text/signage"]
    p = mannwhitneyu(env, obj).pvalue
    ax.set_title(f"Environment cues act at coarser scale (vs landmark + architecture + text: p = {p:.3f})",
                 loc="left", fontsize=10.5)
    ax.grid(axis="y", color="#ECEFF1", lw=0.8)
    fig.text(0.01, -0.13, "share = mean |P(r)| over r ≤ 30 km / mean over all r; 1 = flat profile, "
             "> 1 = concentrated at fine scale; black bar = median", fontsize=8.5, color="#616161")
    save(fig, "fig6_fine_share")


def fig_redundancy(rows):
    i = list(R).index(1000)
    ctx = np.array([r["P"]["ctx"][i] for r in rows])
    iso = np.array([r["P"]["iso"][i] for r in rows])
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    lim = (-3, 8)
    ax.plot(lim, lim, color="#BDBDBD", lw=1, zorder=0)
    ax.scatter(ctx, iso, s=16, color=CUE, alpha=0.6, lw=0)
    ax.set_xscale("symlog", linthresh=0.5)
    ax.set_yscale("symlog", linthresh=0.5)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ticks = [-2, -1, 0, 1, 2, 5]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_yticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("in context: P(1000 km), remove cue from full photo")
    ax.set_ylabel("isolated: cue alone vs nothing")
    ax.text(0.04, 0.95, f"{np.mean(iso > ctx):.0%} of cues above the diagonal\n"
            f"median {np.median(iso):.2f} vs {np.median(ctx):.2f} nats", transform=ax.transAxes, va="top", fontsize=9.5)
    ax.set_title("Cues are partly redundant with the rest of the photo", loc="left", fontsize=10.5)
    save(fig, "fig7_redundancy")


def fig_heatmap(rows):
    blocks = []
    for c in CATS:
        v = [r for r in rows if r["category"] == c]
        v.sort(key=lambda r: -np.mean(r["P"]["ctx"]))
        blocks.append((c, v))
    M = np.array([r["P"]["ctx"] for _, v in blocks for r in v])
    fig, ax = plt.subplots(figsize=(6.2, 10))
    im = ax.imshow(M, aspect="auto", cmap=CMAP, norm=TwoSlopeNorm(0, -1.5, 1.5), interpolation="nearest")
    y = 0
    for c, v in blocks:
        if y:
            ax.axhline(y - 0.5, color="white", lw=2)
        ax.text(-0.7, y + len(v) / 2 - 0.5, f"{c}  ({len(v)})", ha="right", va="center", fontsize=9)
        y += len(v)
    ax.set_yticks([])
    ax.set_xticks(range(len(R)))
    ax.set_xticklabels([f"{r:g}" for r in R])
    ax.set_xlabel("r (km)")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.35, pad=0.03, extend="both")
    cb.set_label("signed P(r) (nats)\nred: cue points at the truth\nblue: cue points away", fontsize=9)
    ax.set_title("All 144 cues: signed in-context evidence by scale", loc="left", fontsize=11)
    save(fig, "fig8_heatmap")


def polar_field(ax, im, F, vmax, size=26, edge="white", star=70):
    """Ring points at log10 radius and their bearing, coloured by F(s) - F(z)."""
    sep = F[0] - F[:A.NR]
    th, rad, val = [], [], []
    for i, r in enumerate(C.RADII):
        for j in range(C.BEARINGS):
            k = 1 + i * C.BEARINGS + j
            th.append(np.radians(137.5 * i + 360.0 * j / C.BEARINGS))
            rad.append(np.log10(r) + 0.6)
            val.append(sep[k])
    ax.scatter(th, rad, c=val, cmap=CMAP, norm=TwoSlopeNorm(0, -vmax, vmax), s=size, edgecolors=edge, linewidths=0.4)
    ax.scatter([0], [0], marker="*", s=star, color=S.INK, zorder=3)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_rticks([0.6, 1.6, 2.6, 3.6])
    ax.set_yticklabels(["1", "10", "100", "1000 km"], fontsize=6.5, color="#757575")
    ax.set_rlabel_position(100)
    ax.set_xticks([])
    ax.set_ylim(0, 4.3)
    ax.grid(color="#E0E0E0", lw=0.6)
    ax.set_axisbelow(True)


def fig_cases(plan, rows):
    data = A.load("geoclip", "pilot")
    by_key = {p["key"]: p for p in plan}
    cols = [S.RED, S.GREEN, S.PURPLE]
    vmax = 1.5
    fig = plt.figure(figsize=(13, 3.6 * len(CASES)))
    gs = fig.add_gridspec(len(CASES), 4, width_ratios=[1.4, 1, 1, 1], wspace=0.45, hspace=0.55,
                          left=0.02, right=0.9, top=0.93, bottom=0.02)
    for row, key in enumerate(CASES):
        p = by_key[key]
        im = A.Image_(data[key], TAU)
        F = A.fields(im, "inp")
        masks = np.load(C.RUNS / "masks" / f"{key}.npz")
        ax = fig.add_subplot(gs[row, 0])
        ax.imshow(Image.open(C.RUNS / "render" / key / "original.png"))
        for k in range(3):
            ax.contour(masks[f"r{k}"], levels=[0.5], colors=[cols[k]], linewidths=1.6)
        ax.axis("off")
        for k, cue in enumerate(p["cues"]):
            pa = fig.add_subplot(gs[row, k + 1], projection="polar")
            polar_field(pa, im, F[k]["ctx"], vmax)
            prof = im.profile(F[k]["ctx"])
            name = cue["name"] if len(cue["name"]) <= 26 else cue["name"][:25] + "…"
            pa.set_title(f"{k + 1}  {name}\n{cue['category']}\nP(10 km) {prof[2]:+.2f}   P(1000 km) {prof[6]:+.2f}",
                         fontsize=8.5, color=S.INK, pad=10)
            pa.plot([np.radians(-60)], [4.15], "s", ms=8, color=cols[k], transform=pa.transData, clip_on=False)
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=TwoSlopeNorm(0, -vmax, vmax))
    cax = fig.add_axes([0.93, 0.35, 0.012, 0.3])
    cb = fig.colorbar(sm, cax=cax, extend="both")
    cb.set_label("F(s) − F(z) (nats)\nred: cue separates the truth\nfrom this point", fontsize=9)
    fig.suptitle("Evidence fields of single cues: each dot is a candidate at distance r (log radius) and its bearing; "
                 "★ = true location", x=0.01, y=0.985, ha="left", fontsize=11)
    save(fig, "fig9_case_fields")


# ---- reframed metrics (analyze_v2.py) ------------------------------------------------------------
REST = S.PURPLE
UNIQUE = S.ORANGE


def v2():
    return json.loads((C.RUNS / "analysis_v2.json").read_text(encoding="utf-8"))


def band(ax, x, trip, color, label, marker="o"):
    """Plot an (est, lo, hi) series: line + markers + CI band."""
    trip = np.asarray(trip, float)
    ax.fill_between(x, trip[:, 1], trip[:, 2], color=color, alpha=0.18, lw=0)
    ax.plot(x, trip[:, 0], "-" + marker, color=color, ms=4, label=label)


def unique_share(plan, B=1000):
    """Share of the photo's evidence lost when the three cues alone are removed (rest kept):
    sum over photos of P(orig - r012) / sum of P(orig - x012); bootstrap over photos."""
    data = A.load("geoclip", "pilot")
    U, T = [], []
    for p in plan:
        im = A.Image_(data[p["key"]], TAU)
        U.append(im.profile(im.orig - im.state("r012")))
        T.append(im.profile(im.orig - im.state("x012")))
    U, T = np.array(U), np.array(T)
    est = U.sum(0) / T.sum(0)
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(B):
        i = rng.integers(0, len(U), len(U))
        draws.append(U[i].sum(0) / T[i].sum(0))
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return np.stack([est, lo, hi], 1)


def panel_share(ax, plan, legend=True):
    d = v2()["shapley4"]
    area = np.mean([p["union_frac"] for p in plan])
    band(ax, R, [x["share"] for x in d], CUE, "Shapley share")
    band(ax, R, unique_share(plan), UNIQUE, "unique share", marker="s")
    ax.axhline(area, color=S.INK, lw=0.9, ls=":")
    ax.text(R[0], area + 0.015, f"area share {area:.0%}", fontsize=7, color="#616161")
    ax.set_ylim(0, 0.9)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("share of the photo's evidence")
    if legend:
        ax.legend(frameon=False, loc="upper right", fontsize=7, handlelength=1.6)


def panel_density(ax, legend=True):
    d = v2()
    band(ax, R, [x["ratio"] for x in d["density"]], CUE, "cue vs equal-area null")
    band(ax, R, [x["density"] for x in d["shapley4"]], REST, "cue vs rest of photo", marker="s")
    ax.axhline(1, color=S.INK, lw=0.9, ls=":")
    ax.set_ylim(0, 4)
    ax.set_ylabel("evidence density (× baseline)")
    if legend:
        ax.legend(frameon=False, loc="upper right", fontsize=7, handlelength=1.6)


def fig_density():
    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    panel_density(ax)
    log_r_axis(ax)
    ax.set_title("Cue regions carry 2–3× more evidence per pixel", loc="left")
    fig.text(0.01, -0.13, "Bands: 95% bootstrap CI over photos.  Null: same shape and area on non-cue content.\n"
             "Rest: Shapley value of everything outside the three cues.", fontsize=7.5, color="#616161")
    save(fig, "fig10_density_ratio")


def fig_share(plan):
    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    panel_share(ax, plan)
    log_r_axis(ax)
    ax.set_title("Three cues hold about half of the photo's evidence", loc="left")
    fig.text(0.01, -0.10, "Shapley share: 4-player Shapley {cue 1, cue 2, cue 3, rest}, cue values summed.  "
             "Unique share: evidence lost when only the cues are removed.\nThe gap is evidence the cues share "
             "with the rest of the photo.  Ratio of sums over 48 photos; bands 95% bootstrap CI.",
             fontsize=7.5, color="#616161")
    save(fig, "fig11_evidence_share")


def fig_mpl_excess():
    d = v2()["mpl_excess"]
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.4))
    ax = axs[0]
    band(ax, R, [x["excess"] for x in d], CUE, "median")
    ax.set_yscale("log")
    ax.set_ylabel(f"λ_cue − λ_null  ({S.UNIT})")
    ax.set_title("a  Null-corrected mPL (pairs with d ≥ r)", loc="left")
    ax = axs[1]
    band(ax, R, [np.array(x["frac"]) * 100 for x in d], CUE, "")
    ax.axhline(50, color=S.INK, lw=0.9, ls=":")
    ax.set_ylim(0, 100)
    ax.set_ylabel("cues above their own null (%)")
    ax.set_title("b  Share of cues with positive excess", loc="left")
    for ax in axs:
        log_r_axis(ax)
    fig.tight_layout()
    save(fig, "fig12_mpl_excess")


def fig_direction():
    d = v2()["direction"]
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    band(ax, R, [x["pos"] for x in d], CUE, "points at the truth")
    band(ax, R, [x["neg"] for x in d], S.RED, "misdirects", marker="s")
    ax.axhline(2.5, color=S.INK, lw=0.9, ls=":")
    ax.text(R[-1], 3.2, "null rate per side", fontsize=7, color="#616161", ha="right")
    log_r_axis(ax)
    ax.set_ylim(0, 30)
    ax.set_ylabel("cues beyond null noise (%)")
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    ax.set_title("Direction of cue evidence", loc="left")
    fig.text(0.01, -0.10, "Threshold: 95th percentile of |P_null(r)| over all 144 nulls; bands 95% bootstrap CI.",
             fontsize=7.5, color="#616161")
    save(fig, "fig13_direction")


PART_R = 100                     # scale shown for the partition results
PART_CASES = ["191259820", "244035501", "276477189"]


def fig_partition(plan):
    """Item 5: cross-fitted concentration curve over the 12-segment partition, and segment
    evidence density maps with the SAM3 cue regions outlined."""
    per = json.loads((C.RUNS / "partition_shapley.json").read_text(encoding="utf-8"))
    i = list(R).index(PART_R)
    grid = np.linspace(0, 1, 101)
    curves = []
    for v in per.values():
        A_, B_, area = np.array(v["A"])[:, i], np.array(v["B"])[:, i], np.array(v["area"])
        if v["total"][i] <= 0.5:
            continue
        cs = []
        for rank, val in ((A_, B_), (B_, A_)):          # rank on one half, measure on the other
            o = np.argsort(-(rank / area))
            ca = np.concatenate([[0], np.cumsum(area[o])])
            ce = np.concatenate([[0], np.cumsum(val[o])]) / val.sum()
            cs.append(np.interp(grid, ca, ce))
        curves.append(np.mean(cs, 0))
    curves = np.array(curves)
    rng = np.random.default_rng(0)
    boots = np.array([np.median(curves[rng.integers(0, len(curves), len(curves))], 0) for _ in range(1000)])
    fig = plt.figure(figsize=(12, 6.2))
    ga = fig.add_gridspec(1, 1, left=0.06, right=0.30, top=0.80, bottom=0.26)
    gs = fig.add_gridspec(2, 3, left=0.37, right=0.90, top=0.92, bottom=0.04, hspace=0.14, wspace=0.08)
    ax = fig.add_subplot(ga[0, 0])
    ax.plot([0, 1], [0, 1], color="#BDBDBD", lw=1, ls=":")
    ax.fill_between(grid, *np.percentile(boots, [2.5, 97.5], 0), color=CUE, alpha=0.2, lw=0)
    ax.plot(grid, np.median(curves, 0), color=CUE, lw=2)
    k = np.searchsorted(grid, 0.25)
    ax.plot([0.25, 0.25], [0, np.median(curves, 0)[k]], color=S.INK, lw=0.8, ls="--")
    ax.text(0.27, np.median(curves, 0)[k] - 0.06, f"densest 25% of area:\n{np.median(curves, 0)[k]:.0%} of evidence",
            fontsize=8)
    ax.text(0.62, 0.52, "uniform", fontsize=8, color="#757575", rotation=33)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("share of photo area (densest first)")
    ax.set_ylabel("share of the photo's evidence")
    ax.set_title(f"a  Evidence concentration, r = {PART_R} km", loc="left", fontsize=10)
    ax.text(0.0, -0.3, "Cross-fitted: segments ranked on one half of the\ncoalitions, evidence measured on the other.\n"
            "Median over photos, band 95% bootstrap CI.", transform=ax.transAxes, fontsize=7, color="#616161",
            va="top")
    by_key = {p["key"]: p for p in plan}
    for n, key in enumerate(PART_CASES):
        cue_masks = np.load(C.RUNS / "masks" / f"{key}.npz")
        rgb = Image.open(C.RUNS / "render" / key / "original.png").convert("RGB")
        ax0 = fig.add_subplot(gs[0, n])
        ax0.imshow(rgb)
        for k in range(3):
            ax0.contour(cue_masks[f"r{k}"], levels=[0.5], colors=["white"], linewidths=2.2)
            ax0.contour(cue_masks[f"r{k}"], levels=[0.5], colors=[S.INK], linewidths=1.1, linestyles="--")
        ax0.axis("off")
        ax0.set_title(["b", "c", "d"][n], loc="left", fontsize=10, fontweight="bold")
        if n == 0:
            ax0.text(-0.06, 0.5, "photo + SAM3 cues", transform=ax0.transAxes, rotation=90, ha="right",
                     va="center", fontsize=9)
        v = per[key]
        phi = np.array(v["phi"])[:, i]
        dens = phi / np.array(v["area"])
        pz = np.load(C.RUNS / "partition" / f"{key}.npz")
        labels = pz["labels"]
        photo = np.asarray(Image.open(C.RUNS / "render" / key / "original.png").convert("L"), float) / 255
        dmap = dens[labels] / max(1e-9, phi.sum())     # density relative to uniform spread of the total
        ax = fig.add_subplot(gs[1, n])
        ax.imshow(photo, cmap="gray", alpha=1.0)
        im = ax.imshow(dmap, cmap=CMAP, norm=TwoSlopeNorm(1.0, 0.0, 3.0), alpha=0.6)
        ax.contour(labels, levels=np.arange(labels.max()) + 0.5, colors="white", linewidths=0.4)
        cue = np.logical_or.reduce([np.load(C.RUNS / "masks" / f"{key}.npz")[f"r{k}"] for k in range(3)])
        ax.contour(cue, levels=[0.5], colors=[S.INK], linewidths=1.2, linestyles="--")
        ax.axis("off")
        ax.set_title(f"total {v['total'][i]:.1f} nats", loc="left", fontsize=8.5)
        if n == 0:
            ax.text(-0.06, 0.5, f"evidence density, r = {PART_R} km", transform=ax.transAxes, rotation=90,
                    ha="right", va="center", fontsize=9)
    cax = fig.add_axes([0.915, 0.06, 0.008, 0.36])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("evidence density\n(× uniform)", fontsize=8)
    fig.text(0.37, -0.02, "Bottom row: Shapley value per unit area of 12 colour/position segments (white lines); "
             "dashed: the three SAM3 cue regions.", fontsize=7.5, color="#616161")
    save(fig, "fig14_partition")


MAIN_CASES = [("191259820", 0, "ocean and rocky shoreline"), ("244035501", 0, "twin-towered building"),
              ("276477189", 0, "French-language sign")]


def square_crop(img, mask):
    """Largest square crop of the photo, centred on the cue as far as the frame allows."""
    W, H = img.size
    side = min(W, H)
    ys, xs = np.nonzero(mask)
    cx, cy = xs.mean(), ys.mean()
    x0 = int(np.clip(cx - side / 2, 0, W - side))
    y0 = int(np.clip(cy - side / 2, 0, H - side))
    return img.crop((x0, y0, x0 + side, y0 + side)), mask[y0:y0 + side, x0:x0 + side]


def fig_main(plan, rows):
    """Paper main figure: (a) evidence vs null, (b) mPL profile, (c) fine-scale share by category,
    (d) evidence fields of three single cues.  Drawn at 7 in wide for a \textwidth placement."""
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "lines.linewidth": 1.4, "axes.linewidth": 0.8})
    fig = plt.figure(figsize=(7.0, 4.9))
    top = fig.add_gridspec(1, 3, left=0.075, right=0.985, top=0.95, bottom=0.6, wspace=0.8,
                           width_ratios=[1, 1, 1.15])
    bot = fig.add_gridspec(1, 7, left=0.01, right=0.925, top=0.42, bottom=0.03, wspace=0.12,
                           width_ratios=[1, 1, 1, 1, 1, 1, 0.07])

    # (a) evidence share, (b) evidence density
    for j, (draw, title) in enumerate(((lambda ax: panel_share(ax, plan), "a  Share of the photo's evidence"),
                                       (panel_density, "b  Evidence per unit area"))):
        ax = fig.add_subplot(top[0, j])
        draw(ax)
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100, 1000])
        ax.set_xticklabels(["1", "10", "100", "1000"])
        ax.minorticks_off()
        ax.set_xlabel("r (km)", labelpad=1)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", color="#ECEFF1", lw=0.6)
        ax.legend(frameon=False, loc="upper right", fontsize=6.3, handlelength=1.4)

    # (c) horizontal strip plot, coarsest category at the bottom
    ax = fig.add_subplot(top[0, 2])
    by = {c: [fine_share(r) for r in rows if r["category"] == c] for c in CATS}
    order = sorted(CATS, key=lambda c: np.median(by[c]))
    short = {"environment": "environment", "road/infrastructure": "road/infra.",
             "commercial/cultural": "commercial/cult.", "architecture": "architecture",
             "vehicles/license plates": "vehicles", "landmarks/buildings": "landmarks",
             "text/signage": "text/signage"}
    rng = np.random.default_rng(0)
    for i, c in enumerate(order):
        v = np.array(by[c])
        ax.scatter(v, i + rng.uniform(-0.22, 0.22, len(v)), s=4, color=CUE, alpha=0.5, lw=0)
        ax.plot([np.median(v)] * 2, [i - 0.32, i + 0.32], color=S.INK, lw=1.6)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{short[c]} ({len(by[c])})" for c in order], fontsize=6.5)
    ax.set_xlim(0, 1.5)
    env = by["environment"]
    obj = by["landmarks/buildings"] + by["architecture"] + by["text/signage"]
    ax.set_xlabel(f"share of |evidence| at r ≤ 30 km\n(env. vs landmark/arch./text: "
                  f"p = {mannwhitneyu(env, obj).pvalue:.3f})", labelpad=1, fontsize=7)
    ax.set_title("c  Fine-scale share by category", loc="left")
    ax.grid(axis="x", color="#ECEFF1", lw=0.6)

    # (d) evidence fields
    data = A.load("geoclip", "pilot")
    by_key = {p["key"]: p for p in plan}
    vmax = 1.5
    for n, (key, k, name) in enumerate(MAIN_CASES):
        cue = by_key[key]["cues"][k]
        im = A.Image_(data[key], TAU)
        F = A.fields(im, "inp")[k]["ctx"]
        prof = im.profile(F)
        photo, mask = square_crop(Image.open(C.RUNS / "render" / key / "original.png"),
                                  np.load(C.RUNS / "masks" / f"{key}.npz")[f"r{k}"])
        ax = fig.add_subplot(bot[0, 2 * n])
        ax.imshow(photo)
        ax.contour(mask, levels=[0.5], colors=[S.RED], linewidths=1.0)
        ax.axis("off")
        ax.set_title(f"{name}\n{cue['category']}", fontsize=7, pad=3)
        pa = fig.add_subplot(bot[0, 2 * n + 1], projection="polar")
        polar_field(pa, im, F, vmax, size=11, edge="none", star=35)
        pa.set_yticklabels([])
        pa.set_title(f"P(10 km) {prof[2]:+.2f}\nP(1000 km) {prof[6]:+.2f}", fontsize=6.8, pad=3)
    cax = fig.add_subplot(bot[0, 6])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP, norm=TwoSlopeNorm(0, -vmax, vmax)), cax=cax, extend="both")
    cb.ax.tick_params(labelsize=6)
    cb.set_label("F(s) − F(z)  (nats)", fontsize=6.5)
    fig.text(0.01, 0.485, "d  Evidence field of a single cue", fontsize=8.5, ha="left")
    fig.text(0.01, 0.455, "Dots: candidates z on rings at 1, 3, 10, …, 3000 km (log radius) around the true location ★; "
             "red: the cue separates the truth from z, blue: it favours z.", fontsize=6.8, ha="left", color="#424242")
    S.save(fig, str(OUT / "fig_main.png"), dpi=300)
    fig.savefig(OUT / "fig_main.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    S.apply_style(paper=True)
    if sys.argv[1:] == ["partition"]:
        return fig_partition(json.loads((C.RUNS / "plan.json").read_text(encoding="utf-8")))
    if sys.argv[1:] == ["main"]:
        plan = json.loads((C.RUNS / "plan.json").read_text(encoding="utf-8"))
        rows = json.loads((C.RUNS / "analysis.json").read_text(encoding="utf-8"))["geoclip"]["rows"]
        return fig_main(plan, rows)
    plan = json.loads((C.RUNS / "plan.json").read_text(encoding="utf-8"))
    rows = json.loads((C.RUNS / "analysis.json").read_text(encoding="utf-8"))["geoclip"]["rows"]
    fig_resolution()
    fig_evidence(rows)
    fig_stability(rows)
    fig_operator(rows)
    fig_categories(rows)
    fig_fine_share(rows)
    fig_redundancy(rows)
    fig_heatmap(rows)
    fig_cases(plan, rows)
    fig_density()
    fig_share(plan)
    fig_mpl_excess()
    fig_direction()
    fig_partition(plan)


if __name__ == "__main__":
    main()
