"""MAIN ANALYSIS (decided 2026-09-26; region-only channel since the same evening): original mPL formula for a
mechanism-aware attacker, measured on the protected-region channel only.

A release I is the region re-rendered at L' ~ W_eps(.|L); E is the location-free erase of the same region (same
exterior). The scorer (GeoRanker or StreetCLIP) gives q_I and q_E. The exterior of the region is not protected, so
its evidence belongs to the PRIOR: prior(a) ∝ q_E(a). The region's likelihood of "rendered at c''" is the ratio
l_I(c'') = q_I(c'') / q_E(c''). Knowing the mechanism, the attacker forms

    P(L = a | I, E)  ∝  q_E(a) · Σ_c'' W_eps(c'' | a) · l_I(c'')

and mPL(a,b) = |log post-odds(a,b) − log prior-odds(a,b)| / d(a,b), the original definition (the prior q_E
cancels in the odds), aggregated over city pairs by mean or max. Because W_eps(c''|a) <= e^{eps d(a,b)} W_eps(c''|b),
mPL <= eps holds exactly; at eps -> 0 mPL = 0 and at eps -> inf it equals the face-value REGION evidence of the
true-city render (q_L / q_E). Per image the value is the expectation over the release L' ~ W_eps(.|L).

Reported per attacker: median curve (mean-pair and max-pair), per-image knee eps* (where the mean-pair curve
reaches half of its eps=50 value), plateau (mean-pair at eps=50), plateau / the ORIGINAL image's region evidence
(q_orig / q_E: the ceiling a perfect renderer would reach), the EXTERIOR leakage (q_E vs uniform; outside the
guarantee), and slack to the bound. Face-value curves are kept only as a comparison.
Output: results/main_<attacker>.{json,md}, results/fig_main_<attacker>.png, results/fig_main_compare.png
Run: python experiments/mpl_eps_expmech/analyze_c_aware.py [--attacker georanker streetclip]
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
COLOR = {"georanker": "#2a78d6", "streetclip": "#eb6834"}


def aware_pairs(logq_render, W, ia, ib, d, logq_erase=None):
    """Per-pair |Δ log-odds| / d for the mechanism-aware attacker.
    logq_render: face-value log-belief on one release; logq_erase: on the location-free erase (region-only
    channel: the likelihood is the ratio and the exterior evidence sits in the prior). None = whole-image q."""
    ll = logq_render if logq_erase is None else logq_render - logq_erase
    q = np.exp(ll - ll.max())
    m = np.log(W @ q)
    return np.abs(m[ia] - m[ib]) / d


def _spearman(curve):
    from scipy.stats import spearmanr
    return float(spearmanr(EPS, curve)[0])


def knee(curve):
    """Smallest eps where the curve reaches half of its value at the largest eps (log-linear interpolation)."""
    half = 0.5 * curve[-1]
    k = int(np.argmax(np.asarray(curve) >= half))
    if k == 0:
        return float(EPS[0])
    x0, x1, y0, y1 = np.log(EPS[k - 1]), np.log(EPS[k]), curve[k - 1], curve[k]
    return float(np.exp(x0 + (half - y0) / (y1 - y0) * (x1 - x0)))


def per_image(item, t, D, ia, ib, d):
    n = len(D)
    L = item["gt_cluster"]
    logq = np.stack([scores.seed_mean(t[c]) for c in range(n)])
    lqE = scores.seed_mean(t["erase"])
    face_all = np.abs(em.logodds_pairs(logq - lqE)) / d                 # region evidence of each release, face value
    am, ax, fm = [], [], []
    for eps in EPS:
        W = em.mechanism(D, eps)
        w = W[L]
        per = np.stack([aware_pairs(logq[c], W, ia, ib, d, lqE) for c in range(n)])
        am.append(float(w @ per.mean(1)))
        ax.append(float(w @ per.max(1)))
        fm.append(float(w @ face_all.mean(1)))
    orig = float((np.abs(em.logodds_pairs((t["original"][0] - lqE)[None])[0]) / d).mean())   # region evidence, original
    exterior = float((np.abs(em.logodds_pairs(lqE[None])[0]) / d).mean())                     # erase vs uniform
    return dict(image_id=item["image_id"], label=item["gt_label"], region=item.get("mask_frac"),
                aware_mean=am, aware_max=ax, face_mean=fm, original_face_mean=orig, exterior_mean=exterior,
                knee=knee(am), plateau=am[-1], plateau_over_original=am[-1] / orig if orig > 0 else None,
                plateau_over_face=am[-1] / fm[-1] if fm[-1] > 0 else None)


def run(attacker):
    g = data.geometry()
    D = g["D_km"]
    n = len(D)
    ia, ib = em.pair_index(n)
    d = em.pair_dist_kkm(D)
    jobs, table = scores.load("c1", "selected", attacker)
    rows = [per_image(it, table[it["image_id"]], D, ia, ib, d) for it in jobs["images"]
            if it["image_id"] in table and scores.complete(it, table[it["image_id"]])]
    A = np.array([r["aware_mean"] for r in rows])
    X = np.array([r["aware_max"] for r in rows])
    F = np.array([r["face_mean"] for r in rows])
    summ = dict(attacker=attacker, n_images=len(rows), eps=EPS.tolist(),
                aware_mean=dict(median=np.median(A, 0).tolist(), q25=np.percentile(A, 25, 0).tolist(),
                                q75=np.percentile(A, 75, 0).tolist()),
                aware_max=dict(median=np.median(X, 0).tolist(), q25=np.percentile(X, 25, 0).tolist(),
                               q75=np.percentile(X, 75, 0).tolist()),
                face_mean_median=np.median(F, 0).tolist(),
                original_face_mean_median=float(np.median([r["original_face_mean"] for r in rows])),
                exterior_mean_median=float(np.median([r["exterior_mean"] for r in rows])),
                knee_median=float(np.median([r["knee"] for r in rows])),
                knee_iqr=[float(np.percentile([r["knee"] for r in rows], q)) for q in (25, 75)],
                plateau_median=float(np.median([r["plateau"] for r in rows])),
                plateau_iqr=[float(np.percentile([r["plateau"] for r in rows], q)) for q in (25, 75)],
                plateau_over_original_median=float(np.median([r["plateau_over_original"] for r in rows
                                                              if r["plateau_over_original"] is not None])),
                monotone_images=int(sum(np.all(np.diff(r["aware_mean"]) >= -0.01 * r["plateau"]) for r in rows)),
                spearman_median=float(np.median([_spearman(r["aware_mean"]) for r in rows])),
                slack_at=[{"eps": float(EPS[i]), "median_ratio_to_bound": float(np.median(A[:, i]) / EPS[i])}
                          for i in (0, int(np.argmin(np.abs(EPS - 0.5))), int(np.argmin(np.abs(EPS - 2))))])
    (RESULTS / f"main_{attacker}.json").write_text(json.dumps(dict(summary=summ, images=rows), indent=1,
                                                              ensure_ascii=False), encoding="utf-8")
    lines = [f"# Main result: mPL vs epsilon, mechanism-aware attacker, REGION CHANNEL, likelihood = {attacker} "
             f"({len(rows)} images)",
             "", "| eps | mean-pair mPL median [IQR] | max-pair mPL median | face-value mean-pair | bound |",
             "|---|---|---|---|---|"]
    for e in (0.05, 0.2, 0.5, 1, 2, 5, 10, 20, 50):
        i = int(np.argmin(np.abs(EPS - e)))
        lines.append(f"| {EPS[i]:.2g} | {np.median(A[:, i]):.3f} [{np.percentile(A[:, i], 25):.3f}, "
                     f"{np.percentile(A[:, i], 75):.3f}] | {np.median(X[:, i]):.3f} | {np.median(F[:, i]):.3f} | {EPS[i]:.2g} |")
    lines += ["", f"- monotone curves (no dip larger than 1% of the plateau): {summ['monotone_images']}/{len(rows)}; "
              f"median Spearman(mPL, eps) = {summ['spearman_median']:.3f}",
              f"- knee eps* (half of the eps=50 value): median {summ['knee_median']:.2f} "
              f"(IQR {summ['knee_iqr'][0]:.2f}-{summ['knee_iqr'][1]:.2f})",
              f"- plateau (mean-pair at eps=50): median {summ['plateau_median']:.3f} "
              f"(IQR {summ['plateau_iqr'][0]:.3f}-{summ['plateau_iqr'][1]:.3f}); "
              f"= {summ['plateau_over_original_median']:.0%} of the original image's REGION evidence "
              f"({summ['original_face_mean_median']:.3f}; the ceiling for a perfect renderer)",
              f"- exterior leakage (erase image vs uniform prior, outside the guarantee): median "
              f"{summ['exterior_mean_median']:.3f}",
              "- slack to the bound (median mPL / eps): " + ", ".join(f"eps={s['eps']:.2g}: {s['median_ratio_to_bound']:.2f}"
                                                                   for s in summ["slack_at"])]
    (RESULTS / f"main_{attacker}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    plot_one(summ, RESULTS / f"fig_main_{attacker}.png")
    return summ


def style(ax, title):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, color="#e4e3dd", lw=0.8)
    ax.set_xlabel("epsilon (nats / 1000 km)")
    ax.set_ylabel("mPL (nats / 1000 km)")
    ax.set_title(title, fontsize=10, loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def plot_one(s, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = COLOR[s["attacker"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, name in ((axes[0], "aware_mean", "mean over city pairs"), (axes[1], "aware_max", "max over city pairs")):
        b = s[key]
        ax.plot(EPS, b["median"], color=col, lw=2.5, label=f"mechanism-aware attacker, {s['attacker']} (median)")
        ax.fill_between(EPS, b["q25"], b["q75"], color=col, alpha=0.2, lw=0, label="IQR over images")
        if key == "aware_mean":
            ax.plot(EPS, s["face_mean_median"], color="#6b6a64", lw=1.5, ls="--", label="release taken at face value")
            ax.axhline(s["original_face_mean_median"], color="#1f1f1e", ls=":", lw=1.2,
                       label="original image, region evidence (renderer ceiling)")
            ax.axhline(s["exterior_mean_median"], color="#e53935", ls="-.", lw=1.0,
                       label="exterior leakage (not covered by eps)")
            ax.axvline(s["knee_median"], color=col, lw=1, ls=":")
        ax.plot(EPS, EPS, color="#9a9890", lw=1.2, label="bound mPL = eps")
        style(ax, f"mPL = |log post-odds - log prior-odds| / d, {name}")
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle(f"Experiment C ({s['n_images']} images), region channel: knee eps* = {s['knee_median']:.2f}, plateau = "
                 f"{s['plateau_median']:.3f} ({s['plateau_over_original_median']:.0%} of the original's region evidence)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_compare(summs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for s in summs:
        col = COLOR[s["attacker"]]
        axes[0].plot(EPS, s["aware_mean"]["median"], color=col, lw=2.5,
                     label=f"{s['attacker']} (knee {s['knee_median']:.2f}, plateau {s['plateau_median']:.3f})")
        axes[0].fill_between(EPS, s["aware_mean"]["q25"], s["aware_mean"]["q75"], color=col, alpha=0.15, lw=0)
        axes[1].plot(EPS, np.array(s["aware_mean"]["median"]) / s["plateau_median"], color=col, lw=2.5,
                     label=s["attacker"])
        axes[1].axvline(s["knee_median"], color=col, lw=1, ls=":")
    axes[0].plot(EPS, EPS, color="#9a9890", lw=1.2, label="bound mPL = eps")
    style(axes[0], "mean-pair mPL, mechanism-aware attacker")
    axes[1].set_xscale("log")
    axes[1].grid(True, color="#e4e3dd", lw=0.8)
    axes[1].set_xlabel("epsilon (nats / 1000 km)")
    axes[1].set_ylabel("mPL / plateau")
    axes[1].set_title("normalised by each attacker's plateau (dotted: knee)", fontsize=10, loc="left")
    for sp in ("top", "right"):
        axes[1].spines[sp].set_visible(False)
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    axes[1].legend(fontsize=8, frameon=False)
    fig.suptitle("Same releases, two likelihood models (region channel)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_compare_linear(summs, path):
    """Linear y (left: log x; right: linear x) so the plateau and the gap to the bound read directly."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, xlog, emax in ((axes[0], True, 50.0), (axes[1], False, 12.0)):
        sel = EPS <= emax
        for s in summs:
            col = COLOR[s["attacker"]]
            med = np.array(s["aware_mean"]["median"])
            ax.plot(EPS[sel], med[sel], color=col, lw=2.5,
                    label=f"{s['attacker']} (knee {s['knee_median']:.2f}, plateau {s['plateau_median']:.2f})")
            ax.fill_between(EPS[sel], np.array(s["aware_mean"]["q25"])[sel], np.array(s["aware_mean"]["q75"])[sel],
                            color=col, alpha=0.15, lw=0)
            ax.axhline(s["original_face_mean_median"], color=col, ls=":", lw=1.2,
                       label=f"{s['attacker']}: original image, region evidence")
        ax.plot(EPS[sel], EPS[sel], color="#9a9890", lw=1.2, label="bound mPL = eps")
        if xlog:
            ax.set_xscale("log")
        ax.set_ylim(0, 2.2)
        ax.grid(True, color="#e4e3dd", lw=0.8)
        ax.set_xlabel("epsilon (nats / 1000 km)" + ("" if xlog else ", linear, 0-12"))
        ax.set_ylabel("mean-pair mPL (nats / 1000 km)")
        ax.set_title("mechanism-aware attacker, linear mPL axis" + (", log eps axis" if xlog else ", linear eps axis"),
                     fontsize=10, loc="left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attacker", nargs="*", default=["georanker"], choices=list(scores.SCORE_FILE))
    args = ap.parse_args()
    summs = []
    for att in args.attacker:
        try:
            summs.append(run(att))
        except FileNotFoundError:
            print(f"{att}: no score table yet")
    if len(summs) > 1:
        plot_compare(summs, RESULTS / "fig_main_compare.png")
        plot_compare_linear(summs, RESULTS / "fig_main_compare_linear.png")


if __name__ == "__main__":
    main()
