"""Step 3f (mechanism A): location utility of the releases against eps.

Decided with the user on 2026-10-14, after the content utility (protect_a_utility.py) turned out flat: mechanism A
puts the noise on the location, so the utility that eps trades against is the location the release stands for,
as in location privacy (Shokri et al., CCS 2012: service quality loss; Andres et al., CCS 2013: expected distance
between the real and the reported location).  Fixed before any number was computed:

  utility loss of a release   mean over its cues of the distance (km, haversine) between the true place and the
                              decoy place the cue is redrawn for
  per photo and eps           mean over the 4 releases
  over photos                 median and quartiles; photos whose loss is lower at the largest than at the smallest
                              eps; rank correlation with eps within a photo
  expected value              E[d] of the decoy density (proportional to exp(-eps d / 2) on the sphere), the same at
                              every photo: what the realised decoys estimate
The decoys depend only on the photo, eps and the seed, not on the public photos, so this holds for either corpus.
This loss is set by the mechanism, not read from the image; the content cost of redrawing (protect_a_utility.py)
is the same at every eps and is reported next to it.

  python protect_a_geo_utility.py [--corpus all]
      -> ANALYSIS_<folder>_geo_utility.md, <folder>_geo_utility_stats.json, fig_<folder>_geo_utility.png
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

R_EARTH = 6371.0088


def expected_km(eps):
    """E[d] for the density proportional to exp(-eps d / 2) on the sphere (eps in nats / 1000 km)."""
    th = np.linspace(0, np.pi, 400001)
    w = np.sin(th) * np.exp(-eps / 1000 * R_EARTH * th / 2)
    return float((w * th).sum() / w.sum() * R_EARTH)


def main(variant="loc200"):
    folder = "protect_a" if variant == "all" else f"protect_a_{variant}"
    rows = []
    for p in load_table():
        f = RUNS / folder / p["key"] / "meta.json"
        if not f.exists():
            continue
        meta = json.loads(f.read_text(encoding="utf-8"))
        eps = meta["eps"]
        loss = [float(np.mean([np.mean(m["decoy_km"]) for m in meta["releases"].values() if m["eps"] == e])) for e in eps]
        rows.append(dict(key=p["key"], eps=eps, cues=len(meta["cues"]), loss_km=loss))
    eps, n = rows[0]["eps"], len(rows)
    X = np.array([r["loss_km"] for r in rows])
    rho = [float(np.corrcoef(np.argsort(np.argsort(x)), np.arange(len(eps)))[0, 1]) for x in X]
    L = [f"# Mechanism A, location utility of the releases against eps: {n} photos, public photos: {variant}\n",
         "Utility loss of a release = mean over its cues of the distance between the true place and the cue's decoy place (km).  "
         "Per photo: mean over the 4 releases.  Definitions in protect_a_geo_utility.py.\n",
         "| eps | utility loss (km): median [quartiles] over photos | expected value E[d] of the decoy density (km) |", "|---|---|---|"]
    for i, e in enumerate(eps):
        q = np.percentile(X[:, i], [25, 50, 75])
        L.append(f"| {e:g} | {q[1]:,.0f} [{q[0]:,.0f}, {q[2]:,.0f}] | {expected_km(e):,.0f} |")
    L += [f"\n- photos whose loss is lower at eps {eps[-1]:g} than at eps {eps[0]:g}: {int(np.sum(X[:, -1] < X[:, 0]))} / {n}",
          f"- rank correlation of the loss with eps within a photo: median {np.median(rho):+.2f}, range {min(rho):+.2f} to {max(rho):+.2f}"]
    u = HERE / f"{folder}_utility_stats.json"
    if u.exists():
        U = json.loads(u.read_text(encoding="utf-8"))
        L.append(f"- content cost, the same at every eps (protect_a_utility.py): similarity of the release to the original "
                 f"{np.median([r['whole'][-1] for r in U]):.2f} (whole frame, eps {eps[-1]:g}) against "
                 f"{np.median([r['whole'][0] for r in U]):.2f} (eps {eps[0]:g}); the original is 1")
    (HERE / f"ANALYSIS_{folder}_geo_utility.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (HERE / f"{folder}_geo_utility_stats.json").write_text(json.dumps(rows), encoding="utf-8")
    print("\n".join(L))
    figure(X, eps, folder)


def figure(X, eps, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plotstyle as S
    S.apply_style(paper=True)
    x, n = np.array(eps), len(X)
    med, (lo, hi) = np.median(X, 0), np.percentile(X, [25, 75], 0)
    fig, ax = plt.subplots(figsize=(7.4, 4.9))
    ax.fill_between(x, lo, hi, color=S.BLUE, alpha=0.13, lw=0, label=f"middle half of the {n} photos")
    ax.plot(x, med, color=S.BLUE, lw=2.8, marker="o", ms=6.5, label=f"median of the {n} photos")
    for e in (eps[0], 1, 2, 5, eps[-1]):
        i = eps.index(e)
        ax.annotate(f"{med[i]:,.0f} km", (x[i], med[i]), xytext=(8, 6), textcoords="offset points", ha="left", fontsize=9.5,
                    color=S.INK, fontweight="bold")
    ax.set_xlim(-0.3, x[-1] + 0.6)
    ax.set_xticks(range(0, int(x[-1]) + 1))
    ax.set_ylim(0, 1.08 * hi.max())
    ax.set_xlabel("ε (nats / 1000 km)", fontsize=11)
    ax.set_ylabel("utility loss: distance to the fake location (km)", fontsize=11)
    ax.set_title("Location utility loss against ε: how far from the true place the release is redrawn as", fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.grid(color="#ECEFF1", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    S.save(fig, str(HERE / f"fig_{folder}_geo_utility.png"), dpi=180)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--corpus") + 1] if "--corpus" in sys.argv else "loc200")
