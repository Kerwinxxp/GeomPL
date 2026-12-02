"""Step 3e (mechanism A): utility of the releases against eps - tables and figure.

Definitions in protect_a_utility.py (fixed before any number was computed).  Statistics, also fixed beforehand and
the same as for mPL in protect_a_analyze.py: per photo and eps the mean over the 4 releases; over photos the median;
photos higher at the largest than at the smallest eps; rank correlation with eps within a photo.
Anchors: the reference (the release at eps -> 0) and the original itself (similarity 1).

  python protect_a_utility_analyze.py [--corpus all]
      -> ANALYSIS_<folder>_utility.md, <folder>_utility_stats.json, fig_<folder>_utility.png
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
from cue_table import load_table  # noqa: E402
from segment import RUNS  # noqa: E402

VIEWS = [("whole", "whole frame"), ("regions", "redrawn regions only")]


def load(folder):
    rows = []
    for p in load_table():
        f = RUNS / f"{folder}_utility" / f"{p['key']}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        meta = json.loads((RUNS / folder / p["key"] / "meta.json").read_text(encoding="utf-8"))
        files, eps = list(z["files"]), meta["eps"]
        row = dict(key=p["key"], eps=eps, share=float(z["share"]))
        for v, _ in VIEWS:
            s = dict(zip(files, z[v].tolist()))
            draws = [[s[n] for n, m in meta["releases"].items() if m["eps"] == e] for e in eps]
            row[v] = [float(np.mean(d)) for d in draws]
            row[f"{v}_ref"] = s["ref.png"]
        rows.append(row)
    return rows


def main(variant="loc200"):
    folder = "protect_a" if variant == "all" else f"protect_a_{variant}"
    rows = load(folder)
    eps, n = rows[0]["eps"], len(rows)
    L = [f"# Mechanism A, utility of the releases against eps: {n} photos, public photos: {variant}\n",
         "Utility = cosine similarity of the release to the original photo (CLIP ViT-H image embedding; 1 = the original "
         "itself).  Definitions in protect_a_utility.py.  Per photo: mean over the 4 releases.\n",
         f"Share of the frame that is redrawn (the same at every eps): median {np.median([r['share'] for r in rows]):.2f}, "
         f"range {min(r['share'] for r in rows):.2f} to {max(r['share'] for r in rows):.2f}\n"]
    for v, name in VIEWS:
        X, ref = np.array([r[v] for r in rows]), np.array([r[f"{v}_ref"] for r in rows])
        rho = [float(np.corrcoef(np.argsort(np.argsort(x)), np.arange(len(eps)))[0, 1]) for x in X]
        L += [f"## {name}\n", "| eps | similarity to the original: median [quartiles] | minus the reference (eps -> 0): median | "
              "photos above the reference |", "|---|---|---|---|"]
        for i, e in enumerate(eps):
            q = np.percentile(X[:, i], [25, 50, 75])
            L.append(f"| {e:g} | {q[1]:.3f} [{q[0]:.3f}, {q[2]:.3f}] | {np.median(X[:, i] - ref):+.3f} | {int(np.sum(X[:, i] > ref))} / {n} |")
        q = np.percentile(ref, [25, 50, 75])
        L += [f"| reference (eps -> 0) | {q[1]:.3f} [{q[0]:.3f}, {q[2]:.3f}] | | |",
              f"\n- photos higher at eps {eps[-1]:g} than at eps {eps[0]:g}: {int(np.sum(X[:, -1] > X[:, 0]))} / {n}; "
              f"median difference {np.median(X[:, -1] - X[:, 0]):+.3f}",
              f"- rank correlation with eps within a photo: median {np.median(rho):+.2f}, quartiles {np.percentile(rho, 25):+.2f} to "
              f"{np.percentile(rho, 75):+.2f}",
              f"- distance left to the original at eps {eps[-1]:g}: median 1 - similarity = {np.median(1 - X[:, -1]):.3f} "
              f"(reference: {np.median(1 - ref):.3f})\n"]
    (HERE / f"ANALYSIS_{folder}_utility.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (HERE / f"{folder}_utility_stats.json").write_text(json.dumps(rows), encoding="utf-8")
    print("\n".join(L))
    figure(rows, eps, folder)


def figure(rows, eps, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plotstyle as S
    S.apply_style(paper=True)
    x, n = np.array(eps), len(rows)
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 5.0))
    for ax, (v, name) in zip(axs, VIEWS):
        X, ref = np.array([r[v] for r in rows]), np.median([r[f"{v}_ref"] for r in rows])
        med, (lo, hi) = np.median(X, 0), np.percentile(X, [25, 75], 0)
        ax.fill_between(x, lo, hi, color=S.BLUE, alpha=0.13, lw=0, label=f"middle half of the {n} photos")
        ax.plot(x, med, color=S.BLUE, lw=2.8, marker="o", ms=6.5, label=f"release: median of the {n} photos")
        ax.axhline(ref, color="#616161", lw=1.6, ls="--", label="reference (ε → 0): a redraw that knows nothing of the place")
        for e in (eps[0], 1, 5, eps[-1]):
            i = eps.index(e)
            ax.annotate(f"{med[i]:.3f}", (x[i], med[i]), xytext=(0, 12 if i else 24), textcoords="offset points", ha="center",
                        fontsize=9.5, color=S.INK, fontweight="bold")
        ax.set_xlim(-0.5, x[-1] + 0.5)
        ax.set_xticks(range(0, int(x[-1]) + 1))
        ax.set_ylim(min(lo.min(), ref) - 0.03, 1.0)
        ax.set_xlabel("ε (nats / 1000 km)", fontsize=11)
        ax.set_ylabel("similarity to the original photo (1 = the original)", fontsize=11)
        ax.set_title(f"Utility, {name}", fontsize=11.5, loc="left")
        ax.grid(color="#ECEFF1", lw=0.6)
        ax.set_axisbelow(True)
    axs[0].legend(frameon=False, fontsize=9.5, loc="upper left")
    fig.suptitle(f"How much of the original photo the release keeps, against ε (CLIP ViT-H image similarity; {n} photos)", fontsize=12,
                 x=0.01, ha="left")
    fig.tight_layout()
    S.save(fig, str(HERE / f"fig_{folder}_utility.png"), dpi=180)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--corpus") + 1] if "--corpus" in sys.argv else "loc200")
