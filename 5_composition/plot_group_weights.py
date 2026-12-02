"""Per-category weights of the linear model  L = sum_k alpha_t(k) L_k  (model M4 of fit_composition.py), sorted.

Panel A: whole-image reading (y = L_all), weights and bootstrap intervals read from fit_stats.json (no refit).
Panel B: Bayesian reading (y = L_B = L(sum_k F_k)), same model refit here with the same photo bootstrap
         (1000 resamples, seed 0).  Dashed line: the single common coefficient a of  L = a * sum_k L_k.

  <uv python 3.12> plot_group_weights.py   -> fig_group_weights.png / .pdf, group_weights.json
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
import fit_composition as FC  # noqa: E402
import bayes_composition as BC  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RESAMPLES, SEED, MIN_GROUP = 1000, 0, 10


def fit_m4(obs, groups, target, rng):
    y = np.log([o[target] for o in obs])
    X = FC.design(obs, groups)[1]
    ng = len(groups)
    th = FC.fit("M4", y, X, ng)
    a1 = FC.fit("M1", y, X, ng)
    photos = sorted({o["photo"] for o in obs})
    idx = {p: [i for i, o in enumerate(obs) if o["photo"] == p] for p in photos}
    bs = []
    for _ in range(RESAMPLES):
        sel = np.concatenate([idx[photos[j]] for j in rng.integers(0, len(photos), len(photos))])
        bs.append(FC.fit("M4", y[sel], FC.subset(X, sel), ng))
    bs = np.exp(np.array(bs))
    return np.exp(th), np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0), float(np.exp(a1[0]))


def panel(ax, groups, counts, w, lo, hi, a, title):
    order = np.argsort(-w)
    names = [f"{groups[i]}\n(n={counts[groups[i]]})" for i in order]
    cols = ["#C00000" if counts[groups[i]] >= MIN_GROUP else "0.6" for i in order]
    ax.bar(range(len(order)), w[order], color=cols, width=0.65,
           yerr=[w[order] - lo[order], hi[order] - w[order]], capsize=3, ecolor="0.3")
    ax.axhline(a, color="#1F4E79", ls="--", lw=1.4, label=f"one common coefficient a = {a:.2f}")
    ax.axhline(1, color="k", ls=":", lw=1, label="1 = plain sum")
    ax.set_xticks(range(len(order))); ax.set_xticklabels(names, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("weight α of the cue category"); ax.set_ylim(0, 1.15)
    ax.set_title(title, fontsize=10); ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)


def main():
    from render_single import photos
    stats = json.loads((HERE / "fit_stats.json").read_text(encoding="utf-8"))
    groups, counts = stats["groups"], stats["counts"]
    wA = np.exp(stats["params"]["M4"]); bA = np.exp(np.array(stats["boots"]["M4"]))
    loA, hiA, aA = np.percentile(bA, 2.5, 0), np.percentile(bA, 97.5, 0), float(np.exp(stats["params"]["M1"][0]))

    keys = [p["key"] for p in photos((2, 3, 4, 5)) if (FC.RUNS / "scores" / f"{p['key']}.npz").exists()]
    obs = [BC.enrich(o) for k in keys for o in FC.load_decoys(k)]
    wB, loB, hiB, aB = fit_m4(obs, groups, "L_B", np.random.default_rng(SEED))

    out = {g: dict(n=counts[g], whole_image=[float(wA[i]), float(loA[i]), float(hiA[i])],
                   bayesian=[float(wB[i]), float(loB[i]), float(hiB[i])]) for i, g in enumerate(groups)}
    out["_common_a"] = dict(whole_image=aA, bayesian=aB)
    (HERE / "group_weights.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    fig.suptitle("Per-category weights of  L = Σ_k α_category(k) · L_k   (150 photos, 95% bootstrap over photos; grey = fewer than 10 cues)",
                 fontsize=10.5)
    panel(a, groups, counts, wA, loA, hiA, aA, "A   whole-image reading (y = L_all)")
    panel(b, groups, counts, wB, loB, hiB, aB, "B   Bayesian per-cue reading (y = L_B)")
    fig.tight_layout()
    fig.savefig(HERE / "fig_group_weights.png", dpi=160); fig.savefig(HERE / "fig_group_weights.pdf")
    for g in sorted(groups, key=lambda g: -out[g]["whole_image"][0]):
        print(f"{g:28s} n={counts[g]:3d}  whole {out[g]['whole_image'][0]:.2f} [{out[g]['whole_image'][1]:.2f},{out[g]['whole_image'][2]:.2f}]"
              f"   bayes {out[g]['bayesian'][0]:.2f} [{out[g]['bayesian'][1]:.2f},{out[g]['bayesian'][2]:.2f}]")
    print("common a:", aA, aB)


if __name__ == "__main__":
    main()
