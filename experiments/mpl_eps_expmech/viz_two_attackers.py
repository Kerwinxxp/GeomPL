"""Both attackers on one figure: mean-pair and max-pair mPL vs epsilon (experiment C, region channel).

For every image, every epsilon and every possible release (region re-rendered at c', probability W_eps(c'|L)):
  naive attacker   takes the release at face value (the ORIGINAL pipeline, nothing added):
                   posterior = scorer's belief on the release, prior = scorer's belief on the erase image
                   mPL(a,b) = |(log q_I(a) - log q_I(b)) - (log q_E(a) - log q_E(b))| / d(a,b)
  aware attacker   knows the mechanism: posterior ∝ q_E(a) · Σ_c'' W_eps(c''|a) q_I(c'')/q_E(c''), same prior
Pair aggregation: mean over the 9316 city pairs, and max over them. Per image: expectation over releases.
Across images: median and interquartile band. Dotted: the original image (its region evidence), same aggregation.
Output: results/fig_two_attackers_<scorer>.png (log axes), ..._linear.png, results/two_attackers.md
Run: python experiments/mpl_eps_expmech/viz_two_attackers.py
"""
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
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1f1f1e", "#6b6a64", "#e4e3dd"


def curves(scorer):
    g = data.geometry()
    D = g["D_km"]
    n = len(D)
    ia, ib = em.pair_index(n)
    d = em.pair_dist_kkm(D)
    jobs, table = scores.load("c1", "selected", scorer)
    out = dict(naive_mean=[], naive_max=[], aware_mean=[], aware_max=[], orig_mean=[], orig_max=[])
    for it in jobs["images"]:
        r = table.get(it["image_id"])
        if not r or not scores.complete(it, r):
            continue
        L = it["gt_cluster"]
        lqE = scores.seed_mean(r["erase"])
        ll = np.stack([scores.seed_mean(r[c]) for c in range(n)]) - lqE           # (releases, cities)
        naive = np.abs(ll[:, ia] - ll[:, ib]) / d                                  # (releases, pairs)
        nm, nx = naive.mean(1), naive.max(1)
        ell = np.exp(ll - ll.max(1, keepdims=True))
        rows = {k: [] for k in ("naive_mean", "naive_max", "aware_mean", "aware_max")}
        for eps in EPS:
            W = em.mechanism(D, eps)
            w = W[L]
            m = np.log(ell @ W.T)                                                  # (releases, candidate a)
            aware = np.abs(m[:, ia] - m[:, ib]) / d
            rows["naive_mean"].append(float(w @ nm))
            rows["naive_max"].append(float(w @ nx))
            rows["aware_mean"].append(float(w @ aware.mean(1)))
            rows["aware_max"].append(float(w @ aware.max(1)))
        for k, v in rows.items():
            out[k].append(v)
        lo = r["original"][0] - lqE
        po = np.abs(lo[ia] - lo[ib]) / d
        out["orig_mean"].append(float(po.mean()))
        out["orig_max"].append(float(po.max()))
    return {k: np.array(v) for k, v in out.items()}


def plot(c, scorer, path, log_y):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for ax, agg, name in ((axes[0], "mean", "mean mPL (average over city pairs)"),
                          (axes[1], "max", "max mPL (worst city pair)")):
        for key, col, lab in ((f"naive_{agg}", ORANGE, "attacker does not know the mechanism (original formula)"),
                              (f"aware_{agg}", BLUE, "attacker knows the mechanism")):
            v = c[key]
            ax.plot(EPS, np.median(v, 0), color=col, lw=2.6, label=lab)
            ax.fill_between(EPS, np.percentile(v, 25, 0), np.percentile(v, 75, 0), color=col, alpha=0.16, lw=0)
        ax.plot(EPS, EPS, color="#9a9890", lw=1.3, label="bound: mPL = epsilon")
        ax.axhline(np.median(c[f"orig_{agg}"]), color=INK, ls=":", lw=1.3, label="original image (no protection)")
        ax.set_xscale("log")
        if log_y:
            ax.set_yscale("log")
        else:
            top = 1.25 * max(np.percentile(c[f"naive_{agg}"], 75, 0).max(), np.median(c[f"orig_{agg}"]))
            ax.set_ylim(0, top)
        ax.set_xlabel("epsilon (nats / 1000 km)", fontsize=10)
        ax.set_ylabel("mPL (nats / 1000 km)", fontsize=10)
        ax.set_title(name, fontsize=11, loc="left")
        ax.grid(True, color=GRID, lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=9)
    axes[0].legend(fontsize=8.5, frameon=False, loc="upper left" if log_y else "center left")
    n = len(c["orig_mean"])
    fig.suptitle(f"mPL vs epsilon, two attacker models ({n} images, scorer {scorer}; median and IQR over images)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    lines = ["# mPL vs epsilon for two attacker models (experiment C, region channel)", "",
             "Medians over images, nats / 1000 km. naive = release taken at face value (original formula); "
             "aware = attacker knows the mechanism.", ""]
    for scorer in ("georanker", "streetclip"):
        try:
            c = curves(scorer)
        except FileNotFoundError:
            continue
        plot(c, scorer, RESULTS / f"fig_two_attackers_{scorer}.png", True)
        plot(c, scorer, RESULTS / f"fig_two_attackers_{scorer}_linear.png", False)
        lines += [f"## {scorer} ({len(c['orig_mean'])} images)", "",
                  "| eps | naive mean | aware mean | naive max | aware max | bound |", "|---|---|---|---|---|---|"]
        for e in (0.05, 0.2, 0.5, 1, 2, 5, 10, 20, 50):
            i = int(np.argmin(np.abs(EPS - e)))
            lines.append(f"| {EPS[i]:.2g} | {np.median(c['naive_mean'][:, i]):.3f} | {np.median(c['aware_mean'][:, i]):.3f} | "
                         f"{np.median(c['naive_max'][:, i]):.2f} | {np.median(c['aware_max'][:, i]):.3f} | {EPS[i]:.2g} |")
        lines += ["", f"- original image: mean {np.median(c['orig_mean']):.3f}, max {np.median(c['orig_max']):.2f}", ""]
    (RESULTS / "two_attackers.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
