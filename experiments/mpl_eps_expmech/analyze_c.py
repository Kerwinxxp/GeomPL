"""Experiment C summary: per image, per cue type, renderer fidelity, cross-image tests.

Per image (GeoRanker, 137 merged cities; evidence relative to the eps=0 reference unless noted):
  protected cues (names, categories, display group), region share of the frame
  p(true city) on the original, the location-free erase, and the re-render at the true city
  fidelity = (log q_Lrender(L) - log q_erase(L)) / (log q_orig(L) - log q_erase(L)):
             how much of the region's evidence the true-city re-render restores (1 = all)
  true-city evidence and the permutation-null excess (seed 0) at eps = 0.5, 5, 50
Groups: the display group covering most of the protected area (viz_v2 groups); "small" when
the region covers < 3% of the frame.
Cross-image: sign tests (share of images > 0) with binomial p-values.
Output: results/c1_summary_images.md, results/c1_by_group.md
Run: python experiments/mpl_eps_expmech/analyze_c.py
"""
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runtime import ROOT  # noqa: E402

sys.path.insert(0, str(ROOT))
import analyze_e1 as a  # noqa: E402
import data  # noqa: E402
import expmech as em  # noqa: E402
import scores  # noqa: E402
from viz_v2 import group_of  # noqa: E402

RESULTS = HERE / "results"
EPS_SHOW = (0.5, 5, 50)
SMALL = 0.03


def sign_p(k, n):
    return sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n if n else float("nan")


def main():
    from extract_v2_greedy import cue_list
    g = data.geometry()
    D = g["D_km"]
    d = em.pair_dist_kkm(D)
    jobs, table = scores.load("c1", "selected")
    recs = {r["image_id"]: r for r in data.load_images()}
    idx = {e: int(np.argmin(np.abs(a.EPS - e))) for e in EPS_SHOW}
    rows = []
    for item in jobs["images"]:
        t = table.get(item["image_id"])
        if not t or not scores.complete(item, t):
            continue
        L = item["gt_cluster"]
        rec = recs[item["image_id"]]
        cues = cue_list(rec)
        area = {}
        for i in item["cues"]:
            grp = group_of(cues[i]["category"])[0]
            area[grp] = area.get(grp, 0) + int(cues[i]["raw"].sum())
        frac = item.get("mask_frac", 0.0)
        group = "small (<3%)" if frac < SMALL else max(area, key=area.get)
        lo, le, lL = t["original"][0][L], scores.seed_mean(t["erase"])[L], scores.seed_mean(t[L])[L]
        fid = (lL - le) / (lo - le) if lo - le > 0.1 else float("nan")
        n = len(D)
        logq = np.stack([scores.seed_mean(t[c]) for c in range(n)])
        te = {e: em.true_evidence(logq, D, em.Design.exact(n), e, L) for e in EPS_SHOW}
        te_curve = [em.true_evidence(logq, D, em.Design.exact(n), e, L) for e in a.EPS]
        null = a.permutation_null(item, t, D, L, d)
        ex = {e: null["sys0_mean"][idx[e]] - null["null_mean_med"][idx[e]] for e in EPS_SHOW}
        rows.append(dict(label=item["gt_label"], cues=[cues[i]["name"] for i in item["cues"]], group=group,
                         region=frac, p_orig=float(np.exp(lo)), p_erase=float(np.exp(le)), p_true_render=float(np.exp(lL)),
                         fidelity=float(fid), te=te, excess=ex, te_curve=te_curve))
    lines = ["# Experiment C: per image (GeoRanker)", "",
             "fidelity = share of the region's evidence (original vs erase) restored by re-rendering at the true city. "
             "te = true-city evidence (nats) vs the eps=0 reference; excess = seed-0 systematic mean-pair mPL minus its "
             "permutation-null median.", "",
             "| image | protected cues | group | region | p(true) orig / erase / true-city render | fidelity | "
             "te @ 0.5 / 5 / 50 | excess @ 0.5 / 5 / 50 |", "|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: -r["te"][50]):
        lines.append(f"| {r['label'][:28]} | {'; '.join(c[:22] for c in r['cues'][:3])} | {r['group']} | "
                     f"{r['region']:.2f} | {r['p_orig']:.3f} / {r['p_erase']:.3f} / {r['p_true_render']:.3f} | "
                     f"{r['fidelity']:.2f} | " + " / ".join(f"{r['te'][e]:+.2f}" for e in EPS_SHOW) + " | "
                     + " / ".join(f"{r['excess'][e]:+.3f}" for e in EPS_SHOW) + " |")
    (RESULTS / "c1_summary_images.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    out = [f"# Experiment C by cue group ({len(rows)} images, GeoRanker)", "",
           "Medians; '>0' = images with a positive value and the one-sided sign-test p-value.", "",
           "| group | n | region | fidelity | te @ 0.5 / 5 / 50 | te>0 @ 50 (p) | excess>0 @ 0.5 / 5 (p) |",
           "|---|---|---|---|---|---|---|"]
    groups = sorted({r["group"] for r in rows}, key=lambda k: -sum(r["group"] == k for r in rows))
    for grp in ["all"] + groups:
        sub = rows if grp == "all" else [r for r in rows if r["group"] == grp]
        n = len(sub)
        k50 = sum(r["te"][50] > 0 for r in sub)
        kx = [sum(r["excess"][e] > 0 for r in sub) for e in (0.5, 5)]
        out.append(f"| {grp} | {n} | {np.median([r['region'] for r in sub]):.2f} | "
                   f"{np.nanmedian([r['fidelity'] for r in sub]):.2f} | "
                   + " / ".join(f"{np.median([r['te'][e] for r in sub]):+.2f}" for e in EPS_SHOW)
                   + f" | {k50}/{n} ({sign_p(k50, n):.3f}) | "
                   + " / ".join(f"{k}/{n} ({sign_p(k, n):.3f})" for k in kx) + " |")
    (RESULTS / "c1_by_group.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    plot_groups(rows, RESULTS / "fig_c1_groups.png")


def plot_groups(rows, path):
    """Median (and IQR) true-city evidence vs epsilon: renderable groups vs the rest vs small objects."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sets = [("nature + buildings/landmarks", {"nature", "buildings, landmarks"}, "#2a78d6"),
            ("people, road, text, other, sky", {"people, commerce", "road, vehicles", "text, signs", "other", "sky"},
             "#eb6834"),
            ("small objects (<3% of frame)", {"small (<3%)"}, "#1baf7a")]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for name, members, col in sets:
        sub = np.array([r["te_curve"] for r in rows if r["group"] in members])
        if not len(sub):
            continue
        ax.plot(a.EPS, np.median(sub, 0), color=col, lw=2, label=f"{name} (n={len(sub)})")
        ax.fill_between(a.EPS, np.percentile(sub, 25, 0), np.percentile(sub, 75, 0), color=col, alpha=0.15, lw=0)
    ax.axhline(0, color="#9a9890", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("epsilon (nats / 1000 km)", fontsize=9)
    ax.set_ylabel("true-city evidence vs eps=0 reference (nats)", fontsize=9)
    ax.set_title("Experiment C, GeoRanker: median and IQR over images", fontsize=9, loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(True, color="#e4e3dd", lw=0.8)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
