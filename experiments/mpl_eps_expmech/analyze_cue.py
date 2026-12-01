"""Per-cue mPL vs epsilon (stage k1): the mechanism applied to one cue at a time.

For each (image, cue): region-channel mPL of the mechanism-aware attacker and of the naive attacker (release taken
at face value), mean and max over city pairs, exactly as viz_two_attackers.py; the prior is the location-free
erase of THAT cue. The joint curve (all cues of the image's protected set re-rendered together, experiment C) is
drawn for comparison. Ceiling = the original image's evidence in that cue's region (original vs erase of the cue).
Output: results/fig_cue_curves.png (log axes), results/fig_cue_curves_linear.png, results/cue_curves.md
Run: python experiments/mpl_eps_expmech/analyze_cue.py
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runtime import ROOT  # noqa: E402

sys.path.insert(0, str(ROOT))
import data  # noqa: E402
import expmech as em  # noqa: E402
import scores  # noqa: E402

RESULTS = HERE / "results"
EPS = np.geomspace(0.05, 50, 37)
CUE_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
JOINT, MUTED, GRID, INK = "#1f1f1e", "#6b6a64", "#e4e3dd", "#1f1f1e"


def curves_of(rows, L, D, ia, ib, d):
    n = len(D)
    lqE = scores.seed_mean(rows["erase"])
    ll = np.stack([scores.seed_mean(rows[c]) for c in range(n)]) - lqE
    naive = np.abs(ll[:, ia] - ll[:, ib]) / d
    nm, nx = naive.mean(1), naive.max(1)
    ell = np.exp(ll - ll.max(1, keepdims=True))
    out = dict(aware_mean=[], aware_max=[], naive_mean=[], naive_max=[])
    for eps in EPS:
        W = em.mechanism(D, eps)
        w = W[L]
        m = np.log(ell @ W.T)
        aware = np.abs(m[:, ia] - m[:, ib]) / d
        out["aware_mean"].append(float(w @ aware.mean(1)))
        out["aware_max"].append(float(w @ aware.max(1)))
        out["naive_mean"].append(float(w @ nm))
        out["naive_max"].append(float(w @ nx))
    lo = rows["original"][0] - lqE
    po = np.abs(lo[ia] - lo[ib]) / d
    out["orig_mean"], out["orig_max"] = float(po.mean()), float(po.max())
    out["te_orig"] = float(lo[L])                      # signed true-city evidence of the cue (original vs erase)
    return out


def knee(curve):
    half = 0.5 * curve[-1]
    k = int(np.argmax(np.asarray(curve) >= half))
    if k == 0:
        return float(EPS[0])
    x0, x1, y0, y1 = np.log(EPS[k - 1]), np.log(EPS[k]), curve[k - 1], curve[k]
    return float(np.exp(x0 + (half - y0) / (y1 - y0) * (x1 - x0)))


def style_handles():
    """Legend entries that explain the line styles (colour = cue, style = what is measured)."""
    from matplotlib.lines import Line2D
    return [Line2D([], [], color=MUTED, lw=2.4, ls="-", label="solid: attacker knows the mechanism"),
            Line2D([], [], color=MUTED, lw=1.4, ls="--", label="dashed: attacker does not know it (face value)"),
            Line2D([], [], color=MUTED, lw=1.2, ls=":", label="dotted: original image, no protection")]


XMAX = 20.0


def plot_linear(store, path):
    """Same curves on linear axes (epsilon 0-XMAX). In the max panel the dashed and dotted lines lie far above
    the solid ones, so the axis is cut at the solid curves and their values are written in the panel."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    sel = EPS <= XMAX
    x = np.concatenate([[0.0], EPS[sel]])
    fig, axes = plt.subplots(len(store), 3, figsize=(16, 4.6 * len(store)), squeeze=False,
                             gridspec_kw=dict(width_ratios=[0.9, 1.25, 1.25]))
    for r, (label, arr, cues, joint) in enumerate(store):
        axes[r][0].imshow(arr)
        axes[r][0].set_title(label, fontsize=10, loc="left")
        axes[r][0].axis("off")
        for c, agg in ((1, "mean"), (2, "max")):
            ax = axes[r][c]
            solid_top = max(max(np.array(cv[f"aware_{agg}"])[sel].max() for _, cv in cues),
                            np.array(joint[f"aware_{agg}"])[sel].max())
            if agg == "mean":
                top = 1.15 * max(solid_top, max(cv["orig_mean"] for _, cv in cues),
                                 max(np.array(cv["naive_mean"])[sel].max() for _, cv in cues))
            else:
                top = 1.6 * solid_top
            notes, handles = [], []
            for k, (it, cv) in enumerate(cues):
                col = CUE_COLORS[k % 3]
                ax.plot(x, np.concatenate([[0.0], np.array(cv[f"aware_{agg}"])[sel]]), color=col, lw=2.6)
                nv = np.array(cv[f"naive_{agg}"])[sel]
                ax.plot(EPS[sel], nv, color=col, lw=1.5, ls="--")
                ax.axhline(cv[f"orig_{agg}"], color=col, lw=1.3, ls=":")
                nmax = np.array(cv["naive_max"])[sel]
                handles.append(Line2D([], [], color=col, lw=2.6,
                                      label=f"{it['cue_name'][:26]} ({it['mask_frac']:.1%} of image)\n"
                                            f"   max mPL off the axis: dashed {nmax.min():.0f}-{nmax.max():.0f}, "
                                            f"dotted {cv['orig_max']:.0f}"))
            ax.plot(x, np.concatenate([[0.0], np.array(joint[f"aware_{agg}"])[sel]]), color=JOINT, lw=2.0)
            handles.append(Line2D([], [], color=JOINT, lw=2.0, label="all cues together (experiment C)"))
            ax.plot(x, x, color="#9a9890", lw=1.3)
            handles.append(Line2D([], [], color="#9a9890", lw=1.3, label="bound: mPL = epsilon"))
            ax.set_xlim(0, XMAX)
            ax.set_ylim(0, top)
            ax.grid(True, color=GRID, lw=0.8)
            ax.set_xlabel("epsilon (nats / 1000 km)", fontsize=9)
            ax.set_ylabel(f"{agg} mPL (nats / 1000 km)", fontsize=9)
            ax.set_title(f"{agg} mPL over city pairs", fontsize=10, loc="left")
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.tick_params(labelsize=8)
            if c == 1:                       # colours: under the photograph, clear of the curves
                axes[r][0].legend(handles=handles, fontsize=8.5, frameon=False, loc="upper center",
                                  bbox_to_anchor=(0.5, -0.03), ncol=1)
    fig.suptitle("Per-cue mPL vs epsilon, linear axes: the mechanism applied to one cue at a time (GeoRanker)",
                 x=0.01, y=0.998, ha="left", fontsize=11)
    fig.legend(handles=style_handles(), fontsize=9.5, frameon=False, loc="upper left", ncol=3,
               bbox_to_anchor=(0.005, 0.982))
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from extract_v2_greedy import cue_list
    from render import protected_region
    from viz_c import outline

    g = data.geometry()
    D = g["D_km"]
    ia, ib = em.pair_index(len(D))
    d = em.pair_dist_kkm(D)
    jobs, table = scores.load("k1", "cues")
    cjobs, ctable = scores.load("c1", "selected")
    recs = {r["image_id"]: r for r in data.load_images()}
    by_img = defaultdict(list)
    for it in jobs["images"]:
        rows = table.get(it["image_id"])
        if rows and scores.complete(it, rows):
            by_img[it["source_image_id"]].append((it, curves_of(rows, it["gt_cluster"], D, ia, ib, d)))
    imgs = [i for i in by_img if by_img[i]]
    fig, axes = plt.subplots(len(imgs), 3, figsize=(16, 4.4 * len(imgs)), squeeze=False,
                             gridspec_kw=dict(width_ratios=[0.9, 1.25, 1.25]))
    lines = ["# Per-cue mPL vs epsilon (GeoRanker, mechanism-aware attacker, region channel)", "",
             "One cue re-rendered at a time; the others stay original. mPL in nats / 1000 km; ceiling = original image's "
             "evidence in that cue's region.", "",
             "| image | cue | category | region | mean mPL @ eps 0.5 / 5 / 50 | max mPL @ 0.5 / 5 / 50 | knee eps* | "
             "ceiling mean | plateau / ceiling | naive mean @ 0.5 / 50 | true-city evidence (nats) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    idx = [int(np.argmin(np.abs(EPS - e))) for e in (0.5, 5, 50)]
    store = []
    for r, sid in enumerate(imgs):
        citem = next(i for i in cjobs["images"] if i["image_id"] == sid)
        joint = curves_of(ctable[sid], citem["gt_cluster"], D, ia, ib, d)
        arr = np.asarray(data.load_image(recs[sid]))
        cl = cue_list(recs[sid])
        for k, (it, _) in enumerate(by_img[sid]):
            col = tuple(int(CUE_COLORS[k % 3][i:i + 2], 16) for i in (1, 3, 5))
            arr = outline(arr, protected_region(cl[it["cue_index"]]["raw"]), col=col, width=5)
        axes[r][0].imshow(arr)
        axes[r][0].set_title(f"{citem['gt_label']}", fontsize=10, loc="left")
        axes[r][0].axis("off")
        for c, agg in ((1, "mean"), (2, "max")):
            ax = axes[r][c]
            for k, (it, cv) in enumerate(by_img[sid]):
                col = CUE_COLORS[k % 3]
                ax.plot(EPS, cv[f"aware_{agg}"], color=col, lw=2.4,
                        label=f"{it['cue_name'][:26]} ({it['mask_frac']:.1%} of image)")
                ax.plot(EPS, cv[f"naive_{agg}"], color=col, lw=1.2, ls="--")
                ax.axhline(cv[f"orig_{agg}"], color=col, lw=1.0, ls=":")
            ax.plot(EPS, joint[f"aware_{agg}"], color=JOINT, lw=2.0, label="all cues together (experiment C)")
            ax.plot(EPS, EPS, color="#9a9890", lw=1.2, label="bound: mPL = epsilon")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(True, color=GRID, lw=0.8)
            ax.set_xlabel("epsilon (nats / 1000 km)", fontsize=9)
            ax.set_ylabel(f"{agg} mPL (nats / 1000 km)", fontsize=9)
            ax.set_title(f"{agg} mPL over city pairs", fontsize=10, loc="left")
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.tick_params(labelsize=8)
            if c == 1:
                ax.legend(fontsize=8, frameon=False, loc="upper left")
            else:
                ax.legend(handles=style_handles(), fontsize=8, frameon=False, loc="lower right")
        store.append((citem["gt_label"], arr, by_img[sid], joint))
        for it, cv in by_img[sid]:
            f = lambda key: " / ".join(f"{cv[key][i]:.3f}" for i in idx)  # noqa: E731
            lines.append(f"| {citem['gt_label'][:22]} | {it['cue_name'][:26]} | {it['cue_category']} | {it['mask_frac']:.3f} | "
                         f"{f('aware_mean')} | {f('aware_max')} | {knee(cv['aware_mean']):.2f} | {cv['orig_mean']:.3f} | "
                         f"{cv['aware_mean'][-1] / cv['orig_mean']:.0%} | {cv['naive_mean'][idx[0]]:.3f} / "
                         f"{cv['naive_mean'][-1]:.3f} | {cv['te_orig']:+.2f} |")
        f = lambda key: " / ".join(f"{joint[key][i]:.3f}" for i in idx)  # noqa: E731
        lines.append(f"| {citem['gt_label'][:22]} | **all cues together** | - | {citem.get('mask_frac', float('nan')):.3f} | "
                     f"{f('aware_mean')} | {f('aware_max')} | {knee(joint['aware_mean']):.2f} | {joint['orig_mean']:.3f} | "
                     f"{joint['aware_mean'][-1] / joint['orig_mean']:.0%} | {joint['naive_mean'][idx[0]]:.3f} / "
                     f"{joint['naive_mean'][-1]:.3f} | {joint['te_orig']:+.2f} |")
    fig.suptitle("Per-cue mPL vs epsilon: the mechanism applied to one cue at a time (GeoRanker)", x=0.01, ha="left",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_cue_curves.png", dpi=150)
    plt.close(fig)
    plot_linear(store, RESULTS / "fig_cue_curves_linear.png")
    (RESULTS / "cue_curves.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
