"""E1 curves: GeoRanker mPL vs epsilon, one category protected at a time (exact design).

For each complete image (all 137 cities rendered; seeds averaged where there are several) and each epsilon on a log grid:
  systematic mPL, per-draw mPL (expmech.empirical_pairs) and the ideal informed-attacker
  mPL (expmech.ideal_pairs), aggregated over candidate pairs as mean pair, max pair and
  distance bins. Reference points, both measured against the same eps=0 reference l_0:
  the original image, and the re-render floor = |l(erase seed 0) - l(erase seed 1)|/d
  (two renders from one location-free prompt: what renderer randomness alone produces).
Across images: median and interquartile range per epsilon.
Permutation null (signal check): with seed-0 renders only, the systematic curve is recomputed
after randomly reassigning renders to cities (N_PERM times). Without geographic signal the real
seed-0 curve is exchangeable with these; the null shows how much of the curve's rise with eps
comes from averaging fewer renders. Reported: null median / 95th percentile, and the share of
images whose real seed-0 curve exceeds their own null 95th percentile.
mPL is unsigned, so at large eps (one or two renders carry the weight) a render at the true city
and a render at a random city shift the belief by similar amounts and the permutation test loses
power. The signed true-city evidence (log-belief in L relative to l_0) keeps its power there; it
gets the same seed-0 permutation null.
Transition eps* per image: smallest eps where the systematic mean-pair curve reaches half
of its value at the largest eps.

Output: results/e1_summary[_streetclip].json, e1_report[...].md, fig_e1_*[...].png
Run: python experiments/mpl_eps_expmech/analyze_e1.py [--categories environment ...]
"""
import argparse
import json
import sys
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
BINS_KM = (0, 100, 500, 2000, np.inf)
BIN_NAMES = ["<100 km", "100-500 km", "500-2000 km", ">=2000 km"]
# Reference categorical palette (dataviz skill, light mode), fixed order.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
CAT_COLOR = {"environment": BLUE, "architecture": ORANGE, "commercial/cultural": AQUA,
             "selected": BLUE, "allcues": ORANGE}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"
N_PERM = 50


def image_curves(item, rows, D):
    L = item["gt_cluster"]
    n = D.shape[0]
    design = em.Design.exact(n)
    logq = np.stack([scores.seed_mean(rows[c]) for c in range(n)])   # extra seeds averaged
    d = em.pair_dist_kkm(D)
    orig = rows["original"][0]
    erase0, erase1 = rows["erase"][0], rows["erase"][1]
    floor = np.abs(em.logodds_pairs(erase0[None])[0] - em.logodds_pairs(erase1[None])[0]) / d
    res = dict(image_id=item["image_id"], true=item["gt_label"], mask_frac=item["mask_frac"],
               sys=[], draw=[], ideal=[], true_evidence=[], displacement_km=[])
    for eps in EPS:
        e = em.empirical_pairs(logq, D, design, eps, L, reference_logq=orig)
        res["sys"].append(em.aggregate(e["sys"], d, BINS_KM))
        res["draw"].append(em.aggregate(e["draw"], d, BINS_KM))
        res["ideal"].append(em.aggregate(em.ideal_pairs(D, eps, L), d, BINS_KM))
        res["true_evidence"].append(em.true_evidence(logq, D, design, eps, L))
        res["displacement_km"].append(em.expected_displacement_km(D, eps, L))
    res.update(permutation_null(item, rows, D, L, d))
    res["original"] = em.aggregate(e["reference"][0], d, BINS_KM)
    res["floor"] = em.aggregate(floor, d, BINS_KM)
    sysm = np.array([a["mean"] for a in res["sys"]])
    half = 0.5 * sysm[-1]
    k = int(np.argmax(sysm >= half))
    if k == 0:
        res["eps_star"] = float(EPS[0])
    else:                                            # log-linear interpolation
        x0, x1, y0, y1 = np.log(EPS[k - 1]), np.log(EPS[k]), sysm[k - 1], sysm[k]
        res["eps_star"] = float(np.exp(x0 + (half - y0) / (y1 - y0) * (x1 - x0)))
    return res


def permutation_null(item, rows, D, L, d):
    """Seed-0 systematic curve and its city-permutation null (mean and max pair)."""
    import hashlib
    n = D.shape[0]
    l = em.logodds_pairs(np.stack([rows[c][0] for c in range(n)]))
    seed = int(hashlib.sha256(item["image_id"].encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    perms = np.stack([rng.permutation(n) for _ in range(N_PERM)])
    l0 = l.mean(0)
    keys = ("sys0_mean", "sys0_max", "null_mean_med", "null_mean_p95", "null_max_med", "null_max_p95",
            "te0", "te_null_med", "te_null_p95")
    out = {k: [] for k in keys}
    lt = np.array([rows[c][0][L] for c in range(n)])          # seed-0 log-belief in the true city
    lt0 = lt.mean()
    for eps in EPS:
        w = em.mechanism(D, eps)[L]
        real = np.abs(w @ l - l0) / d
        null = np.abs(w[perms.argsort(1)] @ l - l0) / d      # render i placed at city perms[i]
        out["sys0_mean"].append(float(real.mean()))
        out["sys0_max"].append(float(real.max()))
        nm, nx = null.mean(1), null.max(1)
        out["null_mean_med"].append(float(np.median(nm)))
        out["null_mean_p95"].append(float(np.percentile(nm, 95)))
        out["null_max_med"].append(float(np.median(nx)))
        out["null_max_p95"].append(float(np.percentile(nx, 95)))
        te_null = w[perms.argsort(1)] @ lt - lt0
        out["te0"].append(float(w @ lt - lt0))
        out["te_null_med"].append(float(np.median(te_null)))
        out["te_null_p95"].append(float(np.percentile(te_null, 95)))
    return out


def summarise(curves):
    def band(key, stat, b=None):
        v = np.array([[(c[key][i][stat] if b is None else c[key][i]["bins"][b]) for i in range(len(EPS))]
                      for c in curves])
        return dict(median=np.nanmedian(v, 0).tolist(), q25=np.nanpercentile(v, 25, 0).tolist(),
                    q75=np.nanpercentile(v, 75, 0).tolist(), mean=np.nanmean(v, 0).tolist())
    out = dict(n_images=len(curves), eps=EPS.tolist())
    for key in ("sys", "draw", "ideal"):
        out[key] = {stat: band(key, stat) for stat in ("mean", "max")}
    out["sys_bins"] = [band("sys", None, b) for b in range(len(BIN_NAMES))]
    for ref in ("original", "floor"):
        for stat in ("mean", "max"):
            out[f"{ref}_{stat}_median"] = float(np.median([c[ref][stat] for c in curves]))
    for k in ("sys0_mean", "sys0_max", "null_mean_med", "null_mean_p95", "null_max_med", "null_max_p95",
              "te0", "te_null_med", "te_null_p95"):
        out[k] = np.median([c[k] for c in curves], 0).tolist()
    out["share_te_above_null"] = np.mean([np.array(c["te0"]) > np.array(c["te_null_p95"]) for c in curves],
                                         0).tolist()
    out["share_te_positive"] = np.mean([np.array(c["te0"]) > 0 for c in curves], 0).tolist()
    for stat in ("mean", "max"):
        out[f"share_above_null_{stat}"] = np.mean(
            [np.array(c[f"sys0_{stat}"]) > np.array(c[f"null_{stat}_p95"]) for c in curves], 0).tolist()
    out["eps_star_median"] = float(np.median([c["eps_star"] for c in curves]))
    out["eps_star_iqr"] = [float(np.percentile([c["eps_star"] for c in curves], q)) for q in (25, 75)]
    out["displacement_km_median"] = np.median([c["displacement_km"] for c in curves], 0).tolist()
    out["true_evidence_median"] = np.median([c["true_evidence"] for c in curves], 0).tolist()
    return out


def style(ax):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, which="major", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def displacement_axis(ax, summ):
    disp = np.array(summ["displacement_km_median"])
    ticks_km = [5000, 2000, 500, 100, 20]
    eps_at = [float(np.exp(np.interp(np.log(t), np.log(disp[::-1]), np.log(EPS[::-1])))) for t in ticks_km]
    top = ax.secondary_xaxis("top")
    top.set_xticks(eps_at)
    top.set_xticklabels([f"{t:,}" for t in ticks_km])
    top.tick_params(colors=MUTED, labelsize=7)
    top.set_xlabel("median E[d(L, L')] (km)", fontsize=8, color=MUTED)


def plot_curves(all_summ, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cats = list(all_summ)
    fig, axes = plt.subplots(len(cats), 2, figsize=(10, 3.4 * len(cats)), squeeze=False)
    for r, cat in enumerate(cats):
        s = all_summ[cat]
        for c, stat in enumerate(("mean", "max")):
            ax = axes[r][c]
            for key, color, name, ls in (("sys", BLUE, "systematic", "-"), ("draw", ORANGE, "per-draw", "-"),
                                         ("ideal", MUTED, "ideal (knows mechanism, sees L')", "--")):
                b = s[key][stat]
                ax.plot(EPS, b["median"], color=color, lw=2, ls=ls, label=name)
                if key != "ideal":
                    ax.fill_between(EPS, b["q25"], b["q75"], color=color, alpha=0.15, lw=0)
            ax.fill_between(EPS, s[f"null_{stat}_med"], s[f"null_{stat}_p95"], color=MUTED, alpha=0.18, lw=0,
                            label="permutation null (seed 0, median-p95)")
            ax.axhline(s[f"original_{stat}_median"], color=INK, lw=1, ls=":", label="original image")
            ax.axhline(s[f"floor_{stat}_median"], color=MUTED, lw=1, ls="-.", label="re-render floor")
            ax.plot(EPS, EPS, color=GRID, lw=1)
            style(ax)
            displacement_axis(ax, s)
            ax.set_title(f"{cat} (n={s['n_images']}): {stat}-pair mPL", fontsize=9, color=INK, loc="left")
            ax.set_xlabel("epsilon (nats / 1000 km)", fontsize=8, color=MUTED)
            ax.set_ylabel("mPL (nats / 1000 km)", fontsize=8, color=MUTED)
            if r == 0 and c == 0:
                ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_excess(all_summ, path):
    """Seed-0 systematic curve minus its permutation-null median (the part explained by geography)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for cat, s in all_summ.items():
        col = CAT_COLOR[cat]
        axes[2].plot(EPS, s["te0"], color=col, lw=2, label=cat)
        axes[2].plot(EPS, s["te_null_p95"], color=col, lw=1, ls=":")
        for ax, stat in zip(axes, ("mean", "max")):
            real, med, p95 = (np.array(s[k]) for k in (f"sys0_{stat}", f"null_{stat}_med", f"null_{stat}_p95"))
            ax.plot(EPS, real - med, color=col, lw=2, label=f"{cat} (n={s['n_images']})")
            ax.plot(EPS, p95 - med, color=col, lw=1, ls=":")
    for ax, stat in zip(axes, ("mean", "max")):
        ax.set_xscale("log")
        ax.axhline(0, color=MUTED, lw=1)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_title(f"{stat}-pair: seed-0 systematic minus null median (dotted: null p95 - median)",
                     fontsize=8, color=INK, loc="left")
        ax.set_xlabel("epsilon (nats / 1000 km)", fontsize=8, color=MUTED)
        ax.set_ylabel("excess mPL (nats / 1000 km)", fontsize=8, color=MUTED)
        ax.tick_params(colors=MUTED, labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    ax = axes[2]
    ax.set_xscale("log")
    ax.axhline(0, color=MUTED, lw=1)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_title("signed true-city evidence, seed 0 (dotted: null p95)", fontsize=8, color=INK, loc="left")
    ax.set_xlabel("epsilon (nats / 1000 km)", fontsize=8, color=MUTED)
    ax.set_ylabel("log q(L) - reference (nats)", fontsize=8, color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_categories(all_summ, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for cat, s in all_summ.items():
        med = np.array(s["sys"]["mean"]["median"])
        col = CAT_COLOR[cat]
        axes[0].plot(EPS, med, color=col, lw=2, label=f"{cat} (n={s['n_images']})")
        axes[1].plot(EPS, med / med[-1], color=col, lw=2, label=cat)
        axes[1].axvline(s["eps_star_median"], color=col, lw=1, ls=":")
    style(axes[0])
    axes[0].set_title("systematic mean-pair mPL, median over images", fontsize=9, color=INK, loc="left")
    axes[1].set_xscale("log")
    axes[1].grid(True, color=GRID, lw=0.8)
    axes[1].set_title("normalised by the value at the largest epsilon (dotted: median eps*)", fontsize=9,
                      color=INK, loc="left")
    for ax in axes:
        ax.set_xlabel("epsilon (nats / 1000 km)", fontsize=8, color=MUTED)
        ax.tick_params(colors=MUTED, labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_bins(all_summ, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ramp = ["#9ec5f4", "#5598e7", "#256abf", "#0d366b"]       # ordinal: near -> far
    fig, axes = plt.subplots(1, len(all_summ), figsize=(4.2 * len(all_summ), 3.6), squeeze=False)
    for ax, (cat, s) in zip(axes[0], all_summ.items()):
        for b, name in enumerate(BIN_NAMES):
            ax.plot(EPS, s["sys_bins"][b]["median"], color=ramp[b], lw=2, label=name)
        ax.plot(EPS, EPS, color=GRID, lw=1)
        style(ax)
        ax.set_title(f"{cat}: systematic mPL by pair distance", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("epsilon (nats / 1000 km)", fontsize=8, color=MUTED)
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="e1", help="e1 (categories), c1 (selected), b1 (allcues)")
    ap.add_argument("--categories", nargs="*", default=None)
    ap.add_argument("--attacker", choices=list(scores.SCORE_FILE), default="georanker")
    args = ap.parse_args()
    tag = "" if args.attacker == "georanker" else f"_{args.attacker}"
    cats = args.categories or {"e1": data.CATEGORIES, "c1": ["selected"], "b1": ["allcues"]}[args.stage]
    st = args.stage
    RESULTS.mkdir(exist_ok=True)
    D = data.geometry()["D_km"]
    all_summ, per_image = {}, {}
    for cat in cats:
        try:
            jobs, table = scores.load(st, cat, args.attacker)
        except FileNotFoundError:
            continue
        curves = [image_curves(item, table[item["image_id"]], D) for item in jobs["images"]
                  if item["image_id"] in table and scores.complete(item, table[item["image_id"]])]
        if not curves:
            continue
        all_summ[cat] = summarise(curves)
        per_image[cat] = [dict(image_id=c["image_id"], true=c["true"], mask_frac=c["mask_frac"],
                               eps_star=c["eps_star"], sys_mean_at_max_eps=c["sys"][-1]["mean"],
                               original_mean=c["original"]["mean"], floor_mean=c["floor"]["mean"])
                          for c in curves]
    (RESULTS / f"{st}_summary{tag}.json").write_text(json.dumps(dict(summary=all_summ, images=per_image), indent=1,
                                                        ensure_ascii=False), encoding="utf-8")
    lines = [f"# {st.upper()}: mPL vs epsilon, attacker {args.attacker}", "",
             "Medians over images; mPL in nats / 1000 km; eps* = where the systematic mean-pair curve "
             "reaches half of its value at eps = 50.", "",
             "| category | n | sys mean-pair @ eps=0.5 / 5 / 50 | per-draw @ 0.5 / 5 / 50 | ideal @ 0.5 / 5 / 50 | "
             "original | re-render floor | eps* (IQR) | seed-0 sys / null p95 @ 0.5 / 5 / 50 | "
             "images above null @ 0.5 / 5 / 50 | true-city evidence (nats) @ 0.5 / 5 / 50; share > null p95 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    idx = [int(np.argmin(np.abs(EPS - e))) for e in (0.5, 5, 50)]
    for cat, s in all_summ.items():
        f = lambda key: " / ".join(f"{s[key]['mean']['median'][i]:.3g}" for i in idx)  # noqa: E731
        lines.append(f"| {cat} | {s['n_images']} | {f('sys')} | {f('draw')} | {f('ideal')} | "
                     f"{s['original_mean_median']:.3g} | {s['floor_mean_median']:.3g} | "
                     f"{s['eps_star_median']:.2g} ({s['eps_star_iqr'][0]:.2g}-{s['eps_star_iqr'][1]:.2g}) | "
                     + " / ".join(f"{s['sys0_mean'][i]:.3g}:{s['null_mean_p95'][i]:.3g}" for i in idx) + " | "
                     + " / ".join(f"{s['share_above_null_mean'][i]:.0%}" for i in idx) + " | "
                     + " / ".join(f"{s['te0'][i]:+.3f}" for i in idx) + "; "
                     + " / ".join(f"{s['share_te_above_null'][i]:.0%}" for i in idx) + " |")
    (RESULTS / f"{st}_report{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if all_summ:
        plot_curves(all_summ, RESULTS / f"fig_{st}_curves{tag}.png")
        plot_categories(all_summ, RESULTS / f"fig_{st}_categories{tag}.png")
        plot_bins(all_summ, RESULTS / f"fig_{st}_bins{tag}.png")
        plot_excess(all_summ, RESULTS / f"fig_{st}_excess{tag}.png")


if __name__ == "__main__":
    main()
