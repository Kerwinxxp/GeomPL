"""mPL of the two reference releases (gray-out, JPEG 90) read by the frozen attacker, next to mechanism A.

Decided with the user on 2026-10-25: the references of references.py have their utility measured; this gives them
the privacy axis, so "redraw" and "remove" can be compared on the same privacy-utility plane.  Fixed before any
number was computed; everything as attacker_first_20261011/protect_a_score.py and protect_a_analyze.py:
  images     gray-out (the redrawn pixels set to gray) and JPEG 90 of every protected photo (200), plus the original
             scored again as a check against the stored score
  attacker   GeoCLIP over the photo's 215 candidates, q = softmax(score / 1.33)
  prior      the mechanism's reference R (loc200, eps -> 0), the same prior as the mPL of the releases
  field      F(c) = log q(image)(c) - log q(R)(c); mPL = mean over candidate pairs of |F(a) - F(b)| / d (nats/1000 km),
             and the largest pair; signed evidence by scale E_r = F(true) - mean F(ring r)
  compare    median [quartiles] over photos next to the releases at eps 0.05, 1, 10 (per photo mean over the 4 draws,
             from protect_a_loc200_stats.json) and the unprotected original; paired difference gray-out minus release,
             mean [95% bootstrap over photos, 2000 resamples, seed 0]; photos where gray-out leaks more than the release
  expectation written before the run: gray-out between the release at eps 0.05 and the original (the untouched part
             still carries evidence; the coarse geotag of gray-out was above the release at small eps); JPEG 90 equal
             to the original within noise.

  <uv python 3.12> gray_mpl.py   -> ANALYSIS_gray_mpl.md, gray_mpl_stats.json, fig_gray_mpl.png / .pdf
"""
import os
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP_A = HERE.parent / "attacker_first_20261011"
sys.path.insert(0, str(EXP_A.parent / "cue_scale_pilot_20261005"))
import common as C  # noqa: E402

C.activate("streetclip")
sys.path.insert(0, str(EXP_A))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from cue_table import load_table  # noqa: E402
from segment import RUNS as RUNS_A, original  # noqa: E402

sys.path.insert(0, str(C.ROOT / "experiments/attacker_geoclip"))
from adapter import GeoClipScorer  # noqa: E402

RUNS = Path(os.environ.get("GEOBAYES_RUNS", "D:/GeoBayes_runs")) / "utility_tasks_20261019"
REF = RUNS / "references"
TAU = 1.33
R = np.array(C.RADII)
NR = 1 + len(C.RADII) * C.BEARINGS
RESAMPLES, SEED = 2000, 0
NAMES = ["original.png", "jpeg90.jpg", "gray.png"]


def score():
    (REF / "mpl_scores").mkdir(exist_ok=True)
    todo = [p for p in load_table() if (RUNS_A / "protect_a_loc200" / p["key"] / "meta.json").exists()]
    geo = None
    for p in todo:
        key, dst = p["key"], REF / "mpl_scores" / f"{p['key']}.npz"
        if dst.exists():
            continue
        geo = geo or GeoClipScorer([{"gps": [0.0, 0.0]}])
        stored = np.load(RUNS_A / "protect_a_loc200_scores" / f"{key}.npz")
        gps, kind = C.candidates(*p["gps"])
        assert np.allclose(stored["gps"], gps), key
        with torch.no_grad():
            g = torch.tensor(np.asarray(gps, np.float32), device="cuda")
            geo.gps_features = torch.nn.functional.normalize(geo.location(g), dim=1)
        files = [original(key), REF / "jpeg90" / f"{key}.jpg", REF / "gray" / f"{key}.png"]
        rows = [geo.score([Image.open(f).convert("RGB")])[0] for f in files]
        check = float(np.abs(rows[0] - stored["scores"][list(stored["files"]).index("original.png")]).max())
        np.savez(dst, files=np.array(NAMES), scores=np.array(rows, float), gps=gps, kind=np.array(kind), check=check)
        print(f"scored {key} check {check:.1e}", flush=True)
    return todo


def read(F, d, ia, ib, rings):
    gap = np.abs(F[ia] - F[ib])
    return float((gap / d).mean()), float((gap / d).max()), [float(F[0] - F[:NR][m].mean()) for m in rings]


def main():
    todo = score()
    st = {r["key"]: r for r in json.loads((EXP_A / "protect_a_loc200_stats.json").read_text(encoding="utf-8"))}
    eps = next(iter(st.values()))["eps"]
    rows = []
    for p in todo:
        key = p["key"]
        z = np.load(REF / "mpl_scores" / f"{key}.npz")
        za = np.load(RUNS_A / "protect_a_loc200_scores" / f"{key}.npz")
        lpa = {f: C.logsoftmax(s / TAU) for f, s in zip(za["files"], za["scores"])}
        ref = lpa["ref.png"]
        D = C.pairwise_km(z["gps"])
        ia, ib = np.triu_indices(len(D), k=1)
        d = D[ia, ib] / 1000.0
        rings = np.array([[k == f"ring{r}" for k in list(z["kind"])[:NR]] for r in R])
        row = dict(key=key, check=float(z["check"]), release=st[key]["mpl"], release_max=st[key]["max"],
                   orig=st[key]["orig_mpl"], orig_max=st[key]["orig_max"])
        for name, s in zip(z["files"], z["scores"]):
            L, M, E = read(C.logsoftmax(s / TAU) - ref, d, ia, ib, rings)
            row[str(name)] = dict(mpl=L, max=M, toward=E)
        rows.append(row)
    n = len(rows)
    idx = np.random.default_rng(SEED).integers(0, n, (RESAMPLES, n))
    G = lambda k: np.array([r[k]["mpl"] for r in rows])  # noqa: E731
    GM = lambda k: np.array([r[k]["max"] for r in rows])  # noqa: E731
    rel, relm = np.array([r["release"] for r in rows]), np.array([r["release_max"] for r in rows])
    med = lambda X: f"{np.median(X):.2f} [{np.percentile(X, 25):.2f}, {np.percentile(X, 75):.2f}]"  # noqa: E731
    gray, jpeg, orig = G("gray.png"), G("jpeg90.jpg"), np.array([r["orig"] for r in rows])
    L = [f"# mPL of the reference releases, read by the frozen attacker: {n} photos (prior = R of the loc200 run)\n",
         f"Original scored again: max abs score difference to the stored one {max(r['check'] for r in rows):.1e}.  "
         f"Definitions in gray_mpl.py.\n",
         "| image | mPL, mean pair (nats / 1000 km): median [quartiles] | max pair: median |", "|---|---|---|",
         f"| gray-out (regions removed) | {med(gray)} | {np.median(GM('gray.png')):.0f} |"]
    for e in (0.05, 1, 10):
        i = eps.index(e)
        L.append(f"| mechanism A, eps {e:g} | {med(rel[:, i])} | {np.median(relm[:, i]):.0f} |")
    L += [f"| JPEG 90 | {med(jpeg)} | {np.median(GM('jpeg90.jpg')):.0f} |",
          f"| original (unprotected) | {med(orig)} | {np.median(np.array([r['orig_max'] for r in rows])):.0f} |",
          f"| original, scored again | {med(G('original.png'))} | |", "",
          "Paired, gray-out minus the release (mean over photos [95% bootstrap]); photos where gray-out leaks more:\n",
          "| eps | difference | gray-out higher |", "|---|---|---|"]
    for e in eps:
        i = eps.index(e)
        dd = gray - rel[:, i]
        b = dd[idx].mean(1)
        L.append(f"| {e:g} | {dd.mean():+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}] | {int(np.sum(dd > 0))} / {n} |")
    T = lambda k: np.median(np.array([r[k]["toward"] for r in rows]), 0)  # noqa: E731
    TR = lambda i: np.median(np.array([st[r["key"]]["toward"][i] for r in rows]), 0)  # noqa: E731
    TO = np.median(np.array([st[r["key"]]["orig_toward"] for r in rows]), 0)
    L += ["", "By scale, median signed evidence E_r = F(true) - mean F(ring r) (nats): what the image says FOR the true "
          "place at each scale (mPL above is unsigned: how much the belief moves from R in any direction)\n",
          "| image | " + " | ".join(f"{r:g} km" for r in R) + " |", "|---|" + "---|" * len(R),
          "| gray-out | " + " | ".join(f"{v:+.2f}" for v in T("gray.png")) + " |"]
    for e in (0.05, 1, 10):
        L.append(f"| mechanism A, eps {e:g} | " + " | ".join(f"{v:+.2f}" for v in TR(eps.index(e))) + " |")
    L += ["| JPEG 90 | " + " | ".join(f"{v:+.2f}" for v in T("jpeg90.jpg")) + " |",
          "| original | " + " | ".join(f"{v:+.2f}" for v in TO) + " |",
          "", "Expectation before the run: gray-out between the release at eps 0.05 and the original; JPEG 90 = original."]
    (HERE / "ANALYSIS_gray_mpl.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (HERE / "gray_mpl_stats.json").write_text(json.dumps(rows), encoding="utf-8")
    print("\n".join(L))
    figure(eps, rel, gray, jpeg, orig, n, dict(gray=T("gray.png"), rel={e: TR(eps.index(e)) for e in (0.05, 1, 10)}, orig=TO))


def figure(eps, rel, gray, jpeg, orig, n, tw):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(C.ROOT))
    from belief_elicit import plotstyle as P
    P.apply_style(paper=True)
    x = np.array(eps, float)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    ax.fill_between(x, np.percentile(rel, 25, 0), np.percentile(rel, 75, 0), color=P.BLUE, alpha=0.13, lw=0)
    ax.plot(x, np.median(rel, 0), color=P.BLUE, lw=2.6, marker="o", ms=5, label="mechanism A (redraw for a decoy)")
    for val, col, name in ((np.median(gray), "#455A64", "gray-out (regions removed)"), (np.median(jpeg), P.INK, "JPEG 90"),
                           (np.median(orig), P.RED, "original (unprotected)")):
        ax.axhline(val, color=col, lw=1.6, ls="--")
        left = name.startswith("JPEG")                           # JPEG and original lie on top of each other
        ax.annotate(f"{name}: {val:.2f}", (x[0] if left else x[-1], val), xytext=(0, 4), textcoords="offset points",
                    ha="left" if left else "right", fontsize=9, color=col)
    ax.set_xlim(-0.3, x[-1] + 0.3)
    ax.set_xticks(range(0, int(x[-1]) + 1))
    ax.set_ylim(0, None)
    ax.set_xlabel("ε (nats / 1000 km)", fontsize=10.5)
    ax.set_ylabel("mPL, mean pair (nats / 1000 km)", fontsize=10.5)
    ax.set_title("mPL against the reference R (unsigned: belief moved in any direction)", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    xs = np.arange(len(R))
    for name, v, col, ls in (("original", tw["orig"], P.RED, "--"), ("mechanism A, ε 10", tw["rel"][10], P.BLUE, "-"),
                             ("mechanism A, ε 1", tw["rel"][1], P.CYAN, "-"), ("mechanism A, ε 0.05", tw["rel"][0.05], P.GREEN, "-"),
                             ("gray-out", tw["gray"], "#455A64", "--")):
        ax2.plot(xs, v, color=col, ls=ls, lw=2, marker="o", ms=4, label=name)
    ax2.axhline(0, color="#B0BEC5", lw=0.8)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([f"{r:g}" for r in R], fontsize=9)
    ax2.set_xlabel("scale r (km): true place against the ring at r", fontsize=10.5)
    ax2.set_ylabel("signed evidence for the true place (nats)", fontsize=10.5)
    ax2.set_title("evidence FOR the true place, by scale (median over photos)", fontsize=10, loc="left")
    ax2.legend(frameon=False, fontsize=9, loc="upper left")
    for a in (ax, ax2):
        a.grid(color="#ECEFF1", lw=0.6)
        a.set_axisbelow(True)
    fig.suptitle(f"Redrawing the regions for a decoy against removing them ({n} photos)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        P.save(fig, str(HERE / f"fig_gray_mpl.{ext}"), dpi=180)


if __name__ == "__main__":
    main()
