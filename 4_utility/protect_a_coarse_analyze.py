"""Step 3j (mechanism A): coarse location utility against eps - tables and figure.

Definitions and statistics fixed in protect_a_coarse_utility.py before any number was computed.

  python protect_a_coarse_analyze.py [--corpus all]
      -> ANALYSIS_<folder>_coarse.md, <folder>_coarse_stats.json, fig_<folder>_coarse.png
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

LEVELS = [(1, "street"), (25, "city"), (200, "region"), (750, "country"), (2500, "continent")]
UTILITY = [750, 2500]
RESAMPLES, SEED = 2000, 0


def load(folder):
    rows = []
    for p in load_table():
        key = p["key"]
        f, c = RUNS / folder / key / "meta.json", RUNS / f"{folder}_coarse" / f"{key}.npz"
        if not f.exists() or not c.exists():
            continue
        meta = json.loads(f.read_text(encoding="utf-8"))
        z = np.load(c)
        err = dict(zip(z["files"], z["err_km"].tolist()))
        rows.append(dict(key=key, eps=meta["eps"], original=err["original.png"], ref=err["ref.png"],
                         releases=[[err[n] for n, r in meta["releases"].items() if r["eps"] == e] for e in meta["eps"]]))
    return rows


def accuracy(rows, t, idx):
    """-> per-photo shares (photos, columns) with columns original, R, eps..., and mean, lo, hi in percent."""
    S = np.array([[r["original"] <= t, r["ref"] <= t] + [np.mean(np.array(x) <= t) for x in r["releases"]] for r in rows], float)
    boot = S[idx].mean(1)
    return S, 100 * S.mean(0), 100 * np.percentile(boot, 2.5, 0), 100 * np.percentile(boot, 97.5, 0)


def main(variant="loc200"):
    folder = "protect_a" if variant == "all" else f"protect_a_{variant}"
    rows = load(folder)
    eps, n = rows[0]["eps"], len(rows)
    idx = np.random.default_rng(SEED).integers(0, n, (RESAMPLES, n))
    acc = {t: accuracy(rows, t, idx) for t, _ in LEVELS}
    med = [np.median([r["original"] for r in rows]), np.median([r["ref"] for r in rows])]
    med += [np.median([np.median(r["releases"][i]) for r in rows]) for i in range(len(eps))]
    L = [f"# Mechanism A, coarse location utility read from the release: {n} photos, public photos: {variant}\n",
         "GeoCLIP top-1 over its 100K gallery; accuracy = share of releases predicted within the level (%), "
         "[95% bootstrap interval over photos].  Utility: country and continent.  Definitions in protect_a_coarse_utility.py.\n",
         "| | " + " | ".join(f"{name} {t:g} km" for t, name in LEVELS) + " | median error (km) |",
         "|---|" + "---|" * (len(LEVELS) + 1)]
    names = ["original (no protection)", "reference R (eps -> 0)"] + [f"eps {e:g}" for e in eps]
    for j, name in enumerate(names):
        L.append(f"| {name} | " + " | ".join(f"{acc[t][1][j]:.1f} [{acc[t][2][j]:.1f}, {acc[t][3][j]:.1f}]" for t, _ in LEVELS)
                 + f" | {med[j]:,.0f} |")
    L.append("")
    for t in UTILITY:
        S = acc[t][0]
        d = S[:, -1] - S[:, 2]
        L.append(f"- within {t:g} km, eps {eps[-1]:g} against eps {eps[0]:g}: higher in {int(np.sum(d > 0))}, equal in "
                 f"{int(np.sum(d == 0))}, lower in {int(np.sum(d < 0))} of {n} photos")
    (HERE / f"ANALYSIS_{folder}_coarse.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (HERE / f"{folder}_coarse_stats.json").write_text(json.dumps(rows), encoding="utf-8")
    print("\n".join(L))
    figure(acc, eps, n, folder)


def figure(acc, eps, n, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plotstyle as S
    S.apply_style(paper=True)
    x = np.array(eps)
    fig, axs = plt.subplots(1, len(UTILITY), figsize=(5.8 * len(UTILITY), 4.7))
    for ax, t in zip(axs, UTILITY):
        name = dict((a, b) for a, b in LEVELS)[t]
        _, m, lo, hi = acc[t]
        ax.fill_between(x, lo[2:], hi[2:], color=S.BLUE, alpha=0.13, lw=0, label="95% interval (bootstrap over photos)")
        ax.plot(x, m[2:], color=S.BLUE, lw=2.8, marker="o", ms=6, label=f"release ({n} photos × 4 releases)")
        ax.axhline(m[0], color=S.INK, lw=1.6, ls="--", label="original photo (no protection)")
        ax.axhline(m[1], color="#9E9E9E", lw=1.6, ls="--", label="reference R (ε → 0)")
        for e in (eps[0], 1, 5, eps[-1]):
            i = eps.index(e)
            ax.annotate(f"{m[2 + i]:.0f}%", (x[i], m[2 + i]), xytext=(0, 10), textcoords="offset points", ha="center",
                        fontsize=9.5, color=S.INK, fontweight="bold")
        ax.set_xlim(-0.5, x[-1] + 0.5)
        ax.set_xticks(range(0, int(x[-1]) + 1))
        ax.set_ylim(0, 100)
        ax.set_xlabel("ε (nats / 1000 km)", fontsize=11)
        ax.set_ylabel(f"predicted within {t:,} km (%)", fontsize=11)
        ax.set_title(f"Utility: {name} level ({t:,} km)", fontsize=11.5, loc="left")
        ax.grid(color="#ECEFF1", lw=0.6)
        ax.set_axisbelow(True)
    axs[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("Coarse location utility of the release against ε (GeoCLIP prediction on the released photo)", fontsize=12,
                 x=0.01, ha="left")
    fig.tight_layout()
    S.save(fig, str(HERE / f"fig_{folder}_coarse.png"), dpi=180)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--corpus") + 1] if "--corpus" in sys.argv else "loc200")
