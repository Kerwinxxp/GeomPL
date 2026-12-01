"""Item 5: where in the whole photo is the location evidence?  Defined before seeing any result.

Shapley values of the 12 segments of partition.py by KernelSHAP: coalition values
y_i = log q(. | segments with z_i kept), marginalised over the K inpaintings; v(none) = state x012,
v(all) = the photo.  Least squares with the efficiency constraint sum(phi) = v(all) - v(none),
solved jointly for the whole belief field; segment profile P_j(r) as elsewhere (true location vs
ring r).  The 12 profiles sum exactly to the photo's total profile.

Metrics, per scale r (95% CI: bootstrap over photos):
  reliability     correlation of segment P_j(r) estimated from two disjoint halves of the pairs
  concentration   cross-fitted: segments ranked by evidence density (P_j / area_j) on one half,
                  evidence shares measured on the other half (both directions averaged).  Reported as
                  the share of the photo's evidence held by its densest 25% of area (uniform = 25%).
  cue alignment   evidence density inside vs outside the SAM3 cue regions, attributing a segment's
                  evidence to its pixels uniformly; and the Spearman correlation, per photo, between a
                  segment's density and its cue coverage.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

C.activate("streetclip")

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import analyze as A  # noqa: E402

R = np.array(C.RADII)
TAU = 1.33
B = 2000
TOP_AREA = 0.25


def kernel_shap(Z, Y, v0, v1):
    """Z (m, n) bool, Y (m, D) coalition values -> phi (n, D) with sum(phi) = v1 - v0."""
    Zf = Z.astype(float)
    tot = v1 - v0
    Xr = Zf[:, :-1] - Zf[:, [-1]]
    Yr = Y - v0 - Zf[:, [-1]] * tot
    head, *_ = np.linalg.lstsq(Xr, Yr, rcond=None)
    return np.vstack([head, tot - head.sum(0)])


def concentration(P, area, rank_P):
    """Share of the total evidence held by the densest TOP_AREA of the frame; segments ordered by
    rank_P / area, the last segment counted fractionally."""
    order = np.argsort(-(rank_P / area))
    cum_a = np.cumsum(area[order])
    cum_e = np.cumsum(P[order])
    k = np.searchsorted(cum_a, TOP_AREA)
    prev_a = cum_a[k - 1] if k else 0.0
    prev_e = cum_e[k - 1] if k else 0.0
    frac = (TOP_AREA - prev_a) / area[order][k]
    return (prev_e + frac * P[order][k]) / P.sum()


def boot(per, stat, seed=0):
    rng = np.random.default_rng(seed)
    keys = list(per)
    est = stat([per[k] for k in keys])
    draws = [stat([per[keys[i]] for i in rng.integers(0, len(keys), len(keys))]) for _ in range(B)]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return est, lo, hi


def ci(e, lo, hi, f="{:.2f}"):
    return f"{f.format(e)} [{f.format(lo)}, {f.format(hi)}]"


def main():
    plan = json.loads((C.RUNS / "plan.json").read_text(encoding="utf-8"))
    part = A.load("geoclip", "part")
    pilot = A.load("geoclip", "pilot")
    per = {}
    for p in plan:
        key = p["key"]
        pz = np.load(C.RUNS / "partition" / f"{key}.npz")
        labels, Z = pz["labels"], pz["Z"]
        n = int(labels.max()) + 1
        area = np.bincount(labels.ravel(), minlength=n) / labels.size
        masks = np.load(C.RUNS / "masks" / f"{key}.npz")
        cue = np.logical_or.reduce([masks[f"r{k}"] for k in range(3)])
        cover = np.array([cue[labels == j].mean() for j in range(n)])
        imp = A.Image_(pilot[key], TAU)
        v0, v1 = imp.state("x012"), imp.orig
        lp = {f: C.logsoftmax(s / TAU) for f, s in zip(part[key]["files"], part[key]["scores"])}
        Y = np.array([A.logmeanexp(np.stack([lp[f"c{i:02d}__inp_s{s}.png"] for s in (0, 1)]))
                      for i in range(len(Z))])
        prof = lambda F: np.array([imp.profile(f) for f in F])  # noqa: E731   (n, len(R))
        halves = [np.arange(len(Z)) < len(Z) // 2, np.arange(len(Z)) >= len(Z) // 2]   # pairs stay together
        phi = prof(kernel_shap(Z, Y, v0, v1))
        phiA = prof(kernel_shap(Z[halves[0]], Y[halves[0]], v0, v1))
        phiB = prof(kernel_shap(Z[halves[1]], Y[halves[1]], v0, v1))
        per[key] = dict(phi=phi, A=phiA, B=phiB, area=area, cover=cover, total=imp.profile(v1 - v0),
                        cue_frac=float(cue.mean()))
    L = ["# Item 5: evidence over a content-based 12-segment partition (GeoCLIP, 48 photos)\n",
         "Definitions in analyze_partition.py; 95% CIs bootstrap over photos.  "
         f"Concentration: share of the photo's evidence in its densest {TOP_AREA:.0%} of area "
         "(cross-fitted; uniform spread = 25%).\n",
         "| r km | photo total (nats) | split-half reliability | densest 25% of area holds | "
         "density inside / outside cue regions | per-photo Spearman(density, cue coverage) |",
         "|---|---|---|---|---|---|"]
    out = []
    for i, r in enumerate(R):
        ok = {k: v for k, v in per.items() if v["total"][i] > 0.5}      # photos with evidence at this scale
        tot = boot(per, lambda g: np.median([x["total"][i] for x in g]))
        rel = boot(per, lambda g: np.corrcoef(np.concatenate([x["A"][:, i] for x in g]),
                                              np.concatenate([x["B"][:, i] for x in g]))[0, 1])
        conc = boot(ok, lambda g: np.median([0.5 * (concentration(x["B"][:, i], x["area"], x["A"][:, i])
                                                    + concentration(x["A"][:, i], x["area"], x["B"][:, i]))
                                             for x in g]))
        dens = boot(ok, lambda g: (np.sum([np.sum(x["phi"][:, i] * x["cover"]) for x in g])
                                   / np.sum([np.sum(x["area"] * x["cover"]) for x in g]))
                    / (np.sum([np.sum(x["phi"][:, i] * (1 - x["cover"])) for x in g])
                       / np.sum([np.sum(x["area"] * (1 - x["cover"])) for x in g])))
        rho = boot(ok, lambda g: np.nanmedian([spearmanr(x["phi"][:, i] / x["area"], x["cover"])[0] for x in g]))
        out.append(dict(r=int(r), n_photos=len(ok), total=tot, reliability=rel, concentration=conc,
                        density_ratio=dens, spearman=rho))
        L.append(f"| {r} | {ci(*tot)} | {ci(*rel)} | {ci(100 * conc[0], 100 * conc[1], 100 * conc[2], '{:.0f}%')} "
                 f"(n={len(ok)}) | {ci(*dens)} | {ci(*rho)} |")
    (C.RUNS / "partition_shapley.json").write_text(json.dumps(
        {k: {kk: (vv.tolist() if hasattr(vv, "tolist") else vv) for kk, vv in v.items()} for k, v in per.items()}),
        encoding="utf-8")
    (C.RUNS / "analysis_partition.json").write_text(json.dumps(out, default=float, indent=1), encoding="utf-8")
    (C.HERE / "ANALYSIS_partition.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
