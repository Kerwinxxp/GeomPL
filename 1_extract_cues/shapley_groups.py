"""Step 2d: let the attacker say which parts of each photo are sensitive (first round, vocabulary groups).
Everything below was fixed on 2026-10-11 before any result of this game was looked at; the measurement and
the selection rule are the ones of the cue-scale experiment and of cue table v1.

Game.  Players = the vocabulary groups present in the photo + "other" (players.py); they tile the frame.
v(S) = log q(. | only S kept): GeoCLIP belief (tau = 1.33) over the photo's 215 candidates, marginalised over
the K = 4 inpaintings of the removed area (log-mean-exp).  Exact Shapley values over all 2^n coalitions.
Each value is a belief field, read as a profile P_i(r) = evidence for the true location against the ring at
r km, in nats.  The profiles of a photo sum exactly to its total v(all) - v(none).

Seeds.  K = 4 for the estimate; halves A = seeds 0, 1 and B = seeds 2, 3 are two independent estimates.
Rule.  A player passes at scale r if its evidence density exceeds the photo's average:
P_i(r) / area_i > total(r), with total(r) > 0.  It is sensitive if it passes at MIN_SCALES or more of 8 scales.
Statements about the selected set are cross-fitted (selected on one half, measured on the other).
95% CIs: bootstrap over photos.

  <uv python 3.12> shapley_groups.py   -> ANALYSIS_groups.md, groups_stats.json, RUNS/shapley_groups.json
"""
import json
import sys
from itertools import combinations
from math import factorial
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
import common as C  # noqa: E402

C.activate("streetclip")

import numpy as np  # noqa: E402

import evidence as A  # noqa: E402
from players import load_players  # noqa: E402
from segment import RUNS, photos  # noqa: E402
from vocab import GROUPS  # noqa: E402

R = np.array(C.RADII)
TAU, MIN_SCALES, B = 1.33, 5, 2000
HALVES = {"full": (0, 1, 2, 3), "A": (0, 1), "B": (2, 3)}
CROSS = (("A", "B"), ("B", "A"))


def shapley(im, n, seeds):
    """-> phi (n, n_candidates), total field."""
    def value(S):
        if len(S) == n:
            return im.orig
        z = "".join("1" if i in S else "0" for i in range(n))
        return A.logmeanexp(np.stack([im.lp[f"g{z}__inp_s{s}.png"] for s in seeds]))
    v = {frozenset(S): value(S) for k in range(n + 1) for S in combinations(range(n), k)}
    w = [factorial(k) * factorial(n - k - 1) / factorial(n) for k in range(n)]
    phi = []
    for i in range(n):
        others = [j for j in range(n) if j != i]
        phi.append(sum(w[k] * (v[frozenset(S) | {i}] - v[frozenset(S)])
                       for k in range(n) for S in combinations(others, k)))
    return np.array(phi), v[frozenset(range(n))] - v[frozenset()]


def passes(P, area, total):
    return (P / area[:, None] > total[None]) & (total[None] > 0)


def boot(per, stat, seed=0):
    rng = np.random.default_rng(seed)
    g = list(per.values())
    draws = [stat([g[i] for i in rng.integers(0, len(g), len(g))]) for _ in range(B)]
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return float(stat(g)), float(lo), float(hi)


def pct(t):
    return f"{100 * t[0]:.0f}% [{100 * t[1]:.0f}, {100 * t[2]:.0f}]"


def load():
    per = {}
    for p in photos():
        f = RUNS / "scores" / f"{p['key']}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        im = A.Image_(dict(files=list(z["files"]), scores=z["scores"], gps=z["gps"], kind=list(z["kind"])), TAU)
        labels, names = load_players(p["key"])
        n = len(names)
        rec = dict(names=names, area=np.array([(labels == j).mean() for j in range(n)]))
        for h, seeds in HALVES.items():
            phi, tot = shapley(im, n, seeds)
            prof = np.array([im.profile(x) for x in phi])
            assert np.allclose(prof.sum(0), im.profile(tot))
            rec[{"full": "phi"}.get(h, h)] = prof
            rec[{"full": "total", "A": "totA", "B": "totB"}[h]] = im.profile(tot)
        rec["scales_passed"] = passes(rec["phi"], rec["area"], rec["total"]).sum(1)
        rec["selected"] = rec["scales_passed"] >= MIN_SCALES
        per[p["key"]] = rec
    return per


def main():
    per = load()
    (RUNS / "shapley_groups.json").write_text(json.dumps(
        {k: {kk: (vv.tolist() if hasattr(vv, "tolist") else vv) for kk, vv in v.items()} for k, v in per.items()}),
        encoding="utf-8")
    print(len(per), "photos", flush=True)

    L = [f"# First round: attacker-measured evidence of the vocabulary groups (GeoCLIP, {len(per)} photos)\n",
         "Definitions in shapley_groups.py.  Exact Shapley over all coalitions, K = 4 inpaintings each; 95% CIs by "
         "bootstrap over photos.\n",
         "## 1  Measurement quality\n",
         "| r km | photo total, median (nats) | photos with total > 0 | split-half reliability of the players' evidence |",
         "|---|---|---|---|"]
    for i, r in enumerate(R):
        tot = boot(per, lambda g: np.median([x["total"][i] for x in g]))
        rel = boot(per, lambda g: np.corrcoef(np.concatenate([x["A"][:, i] for x in g]),
                                              np.concatenate([x["B"][:, i] for x in g]))[0, 1])
        L.append(f"| {r} | {tot[0]:.2f} [{tot[1]:.2f}, {tot[2]:.2f}] | {sum(x['total'][i] > 0 for x in per.values())} | "
                 f"{rel[0]:.2f} [{rel[1]:.2f}, {rel[2]:.2f}] |")

    L += ["\n## 2  Where the evidence is, by group\n",
          "Share of all photos' evidence held by the group (ratio of sums), against its share of the area.  "
          f"Sensitive = evidence density above the photo's average at {MIN_SCALES} or more of the 8 scales.\n",
          "| group | photos | sensitive in | share of area | " + " | ".join(f"{r} km" for r in R) + " |",
          "|---|---|---|---|" + "---|" * len(R)]
    groups = {}
    for g in GROUPS + ["other"]:
        have = [x for x in per.values() if g in x["names"]]
        if not have:
            continue
        area = sum(x["area"][x["names"].index(g)] for x in have) / len(per)
        share = [sum(x["phi"][x["names"].index(g), i] for x in have) / sum(x["total"][i] for x in per.values())
                 for i in range(len(R))]
        nsel = sum(bool(x["selected"][x["names"].index(g)]) for x in have)
        groups[g] = dict(photos=len(have), selected=nsel, area=area, share=share)
        L.append(f"| {g} | {len(have)} | {nsel} | {100 * area:.0f}% | " + " | ".join(f"{100 * s:.0f}%" for s in share) + " |")

    nsel = np.array([int(x["selected"].sum()) for x in per.values()])
    L += ["\n## 3  The sensitive set\n",
          "Sensitive players per photo (count: photos): "
          + ", ".join(f"{k}: {int((nsel == k).sum())}" for k in range(nsel.max() + 1)) + "\n",
          "Cross-fitted: players selected with the rule on one seed half, their evidence read on the other half.\n",
          "| r km | share of the photos' evidence in the selected players | their share of the area |", "|---|---|---|"]
    cross = []
    for i, r in enumerate(R):
        def parts(x, s, e):
            pick = passes(x[s], x["area"], x["tot" + s]).sum(1) >= MIN_SCALES
            return x[e][pick, i].sum(), x["tot" + e][i], x["area"][pick].sum()
        cov = boot(per, lambda g: sum(parts(x, s, e)[0] for x in g for s, e in CROSS)
                   / sum(parts(x, s, e)[1] for x in g for s, e in CROSS))
        ar = boot(per, lambda g: np.mean([parts(x, s, e)[2] for x in g for s, e in CROSS]))
        cross.append(dict(r=int(r), coverage=cov, area=ar))
        L.append(f"| {r} | {pct(cov)} | {pct(ar)} |")
    (HERE / "groups_stats.json").write_text(json.dumps(dict(n_photos=len(per), groups=groups, crossfit=cross), indent=1),
                                            encoding="utf-8")
    (HERE / "ANALYSIS_groups.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
