"""Reframed metrics (items 1-4 of the 2026-10-05 plan), defined before looking at their values.

All confidence intervals: 95% percentile bootstrap over images (2000 resamples; the three cues of
a photo stay together).  GeoCLIP, tau = 1.33, K = 4 inpaintings per removal (8 for single cues).

1  Evidence density.  A cue and its null have the same area and shape, so per-area comparison is
   paired: excess E(r) = |P_cue(r)| - |P_null(r)| and ratio of means sum|P_cue| / sum|P_null|.
2  Null-corrected mPL.  lambda_ex(r) = lambda_cue(r) - lambda_null(r) per cue (pairs with d >= r).
3  4-player Shapley over {cue 0, cue 1, cue 2, rest of photo}; v(S) = log q(. | only S kept).
   Efficiency: the four values sum to the photo's total evidence v(all) - v(none).  Reported as
   profiles P(r) of each value: cue share of the total, and evidence per unit area for cues vs rest.
4  Direction.  Privacy loss is unsigned (any belief change); direction is reported separately:
   a cue points at the truth at scale r if P_cue(r) > t(r) and misdirects if P_cue(r) < -t(r),
   t(r) = 95th percentile of |P_null(r)| over all nulls.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

C.activate("streetclip")

import numpy as np  # noqa: E402

import analyze as A  # noqa: E402

R = np.array(C.RADII)
TAU = 1.33
B = 2000


def boot(rows_by_img, stat, seed=0):
    """Percentile CI of stat(list of per-image row lists) under image resampling."""
    rng = np.random.default_rng(seed)
    keys = list(rows_by_img)
    est = stat([rows_by_img[k] for k in keys])
    draws = [stat([rows_by_img[keys[i]] for i in rng.integers(0, len(keys), len(keys))]) for _ in range(B)]
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return est, lo, hi


def flat(groups):
    return [r for g in groups for r in g]


def ci(e, lo, hi, f="{:+.2f}"):
    return f"{f.format(e)} [{f.format(lo)}, {f.format(hi)}]"


def shapley4(im):
    """-> dict player -> field, total field.  Players 0, 1, 2 (cues) and 'R' (rest)."""
    def removed_state(removed):
        cues = "".join(str(k) for k in sorted(p for p in removed if p != "R"))
        if "R" in removed:
            return im.state("x" + cues)
        return im.orig if not cues else im.state("r" + cues)
    players = [0, 1, 2, "R"]
    v = {}
    for n in range(5):
        for kept in combinations(players, n):
            v[frozenset(kept)] = removed_state(set(players) - set(kept))
    w = {0: 1 / 4, 1: 1 / 12, 2: 1 / 12, 3: 1 / 4}       # |S|! (n-|S|-1)! / n!, n = 4
    phi = {}
    for p in players:
        others = [q for q in players if q != p]
        f = 0
        for n in range(4):
            for S in combinations(others, n):
                f = f + w[n] * (v[frozenset(S) | {p}] - v[frozenset(S)])
        phi[p] = f
    return phi, v[frozenset(players)] - v[frozenset()]


def main():
    rows = json.loads((C.RUNS / "analysis.json").read_text(encoding="utf-8"))["geoclip"]["rows"]
    plan = json.loads((C.RUNS / "plan.json").read_text(encoding="utf-8"))
    by_img = {}
    for r in rows:
        by_img.setdefault(r["key"], []).append(r)
    L = ["# Reframed metrics (GeoCLIP, 48 photos, 144 cues)\n",
         "95% CIs: bootstrap over photos.  Definitions in analyze_v2.py.\n"]
    out = {}

    # 1 evidence density
    L.append("## 1  Evidence per area: cue vs equal-area null\n")
    L.append("| r km | median excess abs(P_cue) - abs(P_null) (nats) | ratio of means cue / null |")
    L.append("|---|---|---|")
    out["density"] = []
    for i, r in enumerate(R):
        ex = boot(by_img, lambda g: np.median([abs(x["P"]["ctx"][i]) - abs(x["P"]["null"][i]) for x in flat(g)]))
        ra = boot(by_img, lambda g: np.sum([abs(x["P"]["ctx"][i]) for x in flat(g)])
                  / np.sum([abs(x["P"]["null"][i]) for x in flat(g)]))
        out["density"].append(dict(r=int(r), excess=ex, ratio=ra))
        L.append(f"| {r} | {ci(*ex)} | {ci(*ra, f='{:.2f}')} |")

    # 2 null-corrected mPL
    L.append("\n## 2  Null-corrected mPL, lambda_cue - lambda_null (nats / 1000 km)\n")
    L.append("| r km | median excess | cues with excess > 0 |")
    L.append("|---|---|---|")
    out["mpl_excess"] = []
    for i, r in enumerate(R):
        ex = boot(by_img, lambda g: np.median([x["lam"]["ctx"][i] - x["lam"]["null"][i] for x in flat(g)]))
        fr = boot(by_img, lambda g: np.mean([x["lam"]["ctx"][i] > x["lam"]["null"][i] for x in flat(g)]))
        out["mpl_excess"].append(dict(r=int(r), excess=ex, frac=fr))
        L.append(f"| {r} | {ci(*ex, f='{:.3g}')} | {ci(100 * fr[0], 100 * fr[1], 100 * fr[2], f='{:.0f}%')} |")

    # 4 direction
    L.append("\n## 4  Direction of the evidence (threshold = 95th pct of abs(P_null) at r)\n")
    L.append("| r km | threshold (nats) | cues pointing at truth | cues misdirecting | nulls beyond threshold either way |")
    L.append("|---|---|---|---|---|")
    out["direction"] = []
    for i, r in enumerate(R):
        t = float(np.percentile([abs(x["P"]["null"][i]) for x in rows], 95))
        pos = boot(by_img, lambda g: 100 * np.mean([x["P"]["ctx"][i] > t for x in flat(g)]))
        neg = boot(by_img, lambda g: 100 * np.mean([x["P"]["ctx"][i] < -t for x in flat(g)]))
        nul = 100 * np.mean([abs(x["P"]["null"][i]) > t for x in rows])
        out["direction"].append(dict(r=int(r), t=t, pos=pos, neg=neg))
        L.append(f"| {r} | {t:.2f} | {ci(*pos, f='{:.0f}%')} | {ci(*neg, f='{:.0f}%')} | {nul:.0f}% |")

    # 3 four-player Shapley (needs the x* renders)
    data = A.load("geoclip", "pilot")
    if all(any(f.startswith("x012__") for f in data[p["key"]]["files"]) for p in plan):
        per = {}
        for p in plan:
            im = A.Image_(data[p["key"]], TAU)
            phi, tot = shapley4(im)
            per[p["key"]] = [dict(cue=np.sum([im.profile(phi[k]) for k in range(3)], 0),
                                  rest=im.profile(phi["R"]), total=im.profile(tot),
                                  single=[im.profile(phi[k]) for k in range(3)],
                                  area=p["union_frac"])]
        L.append("\n## 3  Four-player Shapley: three cues vs the rest of the photo\n")
        L.append("Total = the photo's evidence (all kept vs all removed); cue / rest = sums of Shapley values "
                 "(they add up to the total).  Density = evidence per unit of frame area; "
                 "median cue area 31% of the frame.\n")
        L.append("| r km | total (nats) | three cues | rest | cue share of total | density ratio cue / rest |")
        L.append("|---|---|---|---|---|---|")
        out["shapley4"] = []
        for i, r in enumerate(R):
            tot = boot(per, lambda g: np.median([x["total"][i] for x in flat(g)]))
            cue = boot(per, lambda g: np.median([x["cue"][i] for x in flat(g)]))
            rest = boot(per, lambda g: np.median([x["rest"][i] for x in flat(g)]))
            share = boot(per, lambda g: np.sum([x["cue"][i] for x in flat(g)]) / np.sum([x["total"][i] for x in flat(g)]))
            dens = boot(per, lambda g: (np.sum([x["cue"][i] for x in flat(g)]) / np.sum([x["area"] for x in flat(g)]))
                        / (np.sum([x["rest"][i] for x in flat(g)]) / np.sum([1 - x["area"] for x in flat(g)])))
            out["shapley4"].append(dict(r=int(r), total=tot, cue=cue, rest=rest, share=share, density=dens))
            L.append(f"| {r} | {ci(*tot)} | {ci(*cue)} | {ci(*rest)} | {ci(100 * share[0], 100 * share[1], 100 * share[2], f='{:.0f}%')} "
                     f"| {ci(*dens, f='{:.2f}')} |")
        (C.RUNS / "shapley4.json").write_text(json.dumps({k: [dict(cue=v[0]["cue"].tolist(), rest=v[0]["rest"].tolist(),
                                                                    total=v[0]["total"].tolist(),
                                                                    single=[s.tolist() for s in v[0]["single"]],
                                                                    area=v[0]["area"])] for k, v in per.items()}),
                                                 encoding="utf-8")
    else:
        L.append("\n## 3  Four-player Shapley: waiting for the rest-removal renders\n")
    (C.RUNS / "analysis_v2.json").write_text(json.dumps(out, default=float, indent=1), encoding="utf-8")
    (C.HERE / "ANALYSIS_v2.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
