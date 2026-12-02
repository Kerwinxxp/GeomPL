"""Step 3i (mechanism A): content cost of the releases against eps - tables and figure (plan A, 2026-10-14).

Reads protect_a_content_cost.py (PSNR, LPIPS) and protect_a_captions.py (description consistency).  Statistics,
fixed before any number was computed and the same as for mPL: per photo and eps the mean over the releases; over
photos the median and quartiles; the reference R (release at eps -> 0) as anchor; photos whose value at the largest
eps is closer to the original than at the smallest; rank correlation with eps within a photo.
The figure shows the whole-frame values (what a viewer sees, and how Wang et al. NDSS 2026 report them); the
table also has the redrawn regions alone.

  python protect_a_content_analyze.py [--corpus all]
      -> ANALYSIS_<folder>_content.md, <folder>_content_stats.json, fig_<folder>_content.png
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

# metric -> (label, unit, True if higher = closer to the original)
METRICS = {"psnr_whole": ("PSNR, whole frame", "dB", True), "psnr_regions": ("PSNR, redrawn regions", "dB", True),
           "lpips_whole": ("LPIPS, whole frame", "", False), "lpips_regions": ("LPIPS, redrawn regions", "", False),
           "bertscore_f1": ("Description consistency, BERTScore F1", "", True),
           "rougeL_f1": ("Description consistency, ROUGE-L F1", "", True)}
FIGURE = ["psnr_whole", "lpips_whole", "bertscore_f1"]


def load(folder):
    rows = []
    for p in load_table():
        key = p["key"]
        f = RUNS / folder / key / "meta.json"
        c = RUNS / f"{folder}_content" / f"{key}.npz"
        if not f.exists() or not c.exists():
            continue
        meta = json.loads(f.read_text(encoding="utf-8"))
        z = np.load(c)
        val = {m: dict(zip(z["files"], z[m].tolist())) for m in METRICS if m in z.files}
        g = RUNS / f"{folder}_captions" / f"{key}_scores.json"
        if g.exists():
            s = json.loads(g.read_text(encoding="utf-8"))
            for m in ("bertscore_f1", "rougeL_f1"):
                val[m] = {n: v[m] for n, v in s.items()}
        row = dict(key=key, eps=meta["eps"])
        for m, d in val.items():
            per = [[d[n] for n, r in meta["releases"].items() if r["eps"] == e and n in d] for e in meta["eps"]]
            if all(per):
                row[m], row[f"{m}_ref"] = [float(np.mean(x)) for x in per], d["ref.png"]
        rows.append(row)
    return rows


def main(variant="loc200"):
    folder = "protect_a" if variant == "all" else f"protect_a_{variant}"
    rows = load(folder)
    eps = rows[0]["eps"]
    L = [f"# Mechanism A, content cost of the releases against eps, public photos: {variant}\n",
         "Against the original photo.  Definitions in protect_a_content_cost.py and protect_a_captions.py.  Per photo: mean "
         "over the releases; median [quartiles] over photos.  'Closer at eps " + f"{eps[-1]:g}' = photos whose value at eps "
         f"{eps[-1]:g} is closer to the original than at eps {eps[0]:g}.\n"]
    for m, (name, unit, up) in METRICS.items():
        R = [r for r in rows if m in r]
        if not R:
            L.append(f"## {name}: not computed yet\n")
            continue
        X, ref = np.array([r[m] for r in R]), np.array([r[f"{m}_ref"] for r in R])
        sgn = 1 if up else -1
        rho = [float(np.corrcoef(np.argsort(np.argsort(sgn * x)), np.arange(len(eps)))[0, 1]) for x in X]
        L += [f"## {name}{' (' + unit + ')' if unit else ''}, {len(R)} photos\n",
              "| eps | " + " | ".join(f"{e:g}" for e in eps) + " | reference (eps -> 0) |", "|---|" + "---|" * (len(eps) + 1),
              "| median | " + " | ".join(f"{v:.3f}" for v in np.median(X, 0)) + f" | {np.median(ref):.3f} |",
              "| quartiles | " + " | ".join(f"{a:.2f} to {b:.2f}" for a, b in zip(*np.percentile(X, [25, 75], 0))) +
              f" | {np.percentile(ref, 25):.2f} to {np.percentile(ref, 75):.2f} |",
              f"\n- closer to the original at eps {eps[-1]:g} than at eps {eps[0]:g}: {int(np.sum(sgn * (X[:, -1] - X[:, 0]) > 0))} / {len(R)}; "
              f"median paired difference {np.median(X[:, -1] - X[:, 0]):+.3f}",
              f"- rank correlation of 'closeness to the original' with eps within a photo: median {np.median(rho):+.2f}\n"]
    (HERE / f"ANALYSIS_{folder}_content.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (HERE / f"{folder}_content_stats.json").write_text(json.dumps(rows), encoding="utf-8")
    print("\n".join(L))
    figure(rows, eps, folder)


def figure(rows, eps, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plotstyle as S
    S.apply_style(paper=True)
    show = [m for m in FIGURE if any(m in r for r in rows)]
    x = np.array(eps)
    fig, axs = plt.subplots(1, len(show), figsize=(5.4 * len(show), 4.6), squeeze=False)
    for ax, m in zip(axs[0], show):
        name, unit, up = METRICS[m]
        R = [r for r in rows if m in r]
        X, ref = np.array([r[m] for r in R]), np.median([r[f"{m}_ref"] for r in R])
        med, (lo, hi) = np.median(X, 0), np.percentile(X, [25, 75], 0)
        ax.fill_between(x, lo, hi, color=S.BLUE, alpha=0.13, lw=0, label=f"middle half of the {len(R)} photos")
        ax.plot(x, med, color=S.BLUE, lw=2.8, marker="o", ms=6, label=f"release: median of the {len(R)} photos")
        ax.axhline(ref, color="#616161", lw=1.6, ls="--", label="reference (ε → 0)")
        for e in (eps[0], 5, eps[-1]):
            i = eps.index(e)
            ax.annotate(f"{med[i]:.2f}" if unit else f"{med[i]:.3f}", (x[i], med[i]), xytext=(0, 10), textcoords="offset points",
                        ha="center", fontsize=9.5, color=S.INK, fontweight="bold",
                        bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
        ax.set_xlim(-0.5, x[-1] + 0.5)
        ax.set_xticks(range(0, int(x[-1]) + 1))
        ax.set_xlabel("ε (nats / 1000 km)", fontsize=11)
        ax.set_ylabel(f"{name.split(',')[0]}{' (' + unit + ')' if unit else ''}" + ("  ↑ closer to original" if up else "  ↓ closer to original"),
                      fontsize=10.5)
        ax.set_title(name, fontsize=11, loc="left")
        ax.grid(color="#ECEFF1", lw=0.6)
        ax.set_axisbelow(True)
    axs[0, 0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("Content cost of the release against ε (compared with the original photo)", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    S.save(fig, str(HERE / f"fig_{folder}_content.png"), dpi=180)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--corpus") + 1] if "--corpus" in sys.argv else "loc200")
