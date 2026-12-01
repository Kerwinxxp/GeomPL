"""Gap filling, step 3: let the attacker decide which regions are sensitive, among the three LLM
cues and four blocks of the rest of the photo.  Everything below was fixed before any gap-filling
result was looked at.

Game.  Players: cue 0, cue 1, cue 2, block 0..3 (they tile the frame).  v(S) = log q(. | only S
kept), marginalised over the K inpaintings of the removed area (log-mean-exp of GeoCLIP beliefs,
tau = 1.33).  Exact Shapley values over all 128 coalitions; each value is a belief field and is
read as a profile P_i(r) = evidence for the true location against ring r, in nats.  The seven
profiles sum exactly to the photo's total v(all) - v(none).

Seeds.  K = 4 (seeds 0-3) for the full estimate; halves A = seeds 0, 1 and B = seeds 2, 3 are two
independent estimates (K = 2 each).  Every selection below is cross-fitted: players are chosen on
one half and their evidence is measured on the other, both directions averaged, so a player is
never scored with the measurement that selected it.

Filter (the "second pass").  A player is kept as sensitive at scale r if its evidence density
exceeds the photo's average: P_i(r) / area_i > total(r), with total(r) > 0.  No free parameter.

Reported per scale r, 95% CI by bootstrap over photos:
  reliability     correlation of P_i(r) between the halves, for cues and for blocks
  cue share       share of the total held by the three LLM cues (7-player game)
  pass rates      share of LLM cues that pass the filter (the rest are over-proposed);
                  share of blocks that pass (evidence the LLM did not propose)
  coverage, area  of three sets: all LLM cues / LLM cues that pass / all players that pass.
                  Coverage = sum of selected evidence / sum of totals over photos (ratio of sums);
                  area = mean selected share of the frame.
  equal area      players ranked by density on the selection half and taken until the area of the
                  photo's LLM cues is reached (last player fractionally): coverage of this
                  attacker-ranked set against the coverage of the LLM cues at the same area.

  python analyze_gapfill.py   -> ANALYSIS_gapfill.md, RUNS/gapfill_shapley.json, RUNS/analysis_gapfill.json
"""
import json
import sys
from itertools import combinations
from math import factorial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

C.activate("streetclip")

import numpy as np  # noqa: E402

import analyze as A  # noqa: E402

R = np.array(C.RADII)
TAU = 1.33
B = 2000
N = 7
HALVES = {"full": (0, 1, 2, 3), "A": (0, 1), "B": (2, 3)}


def value(im, kept, seeds):
    """Belief field with exactly the players in `kept` present."""
    cues = "".join(str(k) for k in range(3) if k not in kept)
    blocks = [j in kept for j in range(3, N)]
    if all(blocks):
        return im.orig if not cues else im.state("r" + cues, seeds=seeds)
    if not any(blocks):
        return im.state("x" + cues, seeds=seeds)
    z = "".join("1" if i in kept else "0" for i in range(N))
    return A.logmeanexp(np.stack([im.lp[f"g{z}__inp_s{s}.png"] for s in seeds]))


def shapley(im, seeds):
    """-> phi (N, n_candidates), total field."""
    v = {frozenset(S): value(im, set(S), seeds) for n in range(N + 1) for S in combinations(range(N), n)}
    w = [factorial(n) * factorial(N - n - 1) / factorial(N) for n in range(N)]
    phi = []
    for i in range(N):
        others = [j for j in range(N) if j != i]
        f = 0
        for n in range(N):
            for S in combinations(others, n):
                f = f + w[n] * (v[frozenset(S) | {i}] - v[frozenset(S)])
        phi.append(f)
    return np.array(phi), v[frozenset(range(N))] - v[frozenset()]


def passes(P, area, total):
    return (P / area > total) & (total > 0)


def ranked(P_sel, P_eval, area, budget):
    """Evidence (eval half) of the densest players (selection half) up to `budget` of the frame."""
    order = np.argsort(-(P_sel / area))
    got, used = 0.0, 0.0
    for i in order:
        take = min(area[i], budget - used)
        if take <= 0:
            break
        got += P_eval[i] * take / area[i]
        used += take
    return got


def boot(per, stat, seed=0):
    rng = np.random.default_rng(seed)
    keys = list(per)
    est = stat([per[k] for k in keys])
    draws = [stat([per[keys[i]] for i in rng.integers(0, len(keys), len(keys))]) for _ in range(B)]
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return float(est), float(lo), float(hi)


def pct(t):
    return f"{100 * t[0]:.0f}% [{100 * t[1]:.0f}%, {100 * t[2]:.0f}%]"


def num(t, f="{:.2f}"):
    return f"{f.format(t[0])} [{f.format(t[1])}, {f.format(t[2])}]"


def crossfit(x, i, fn):
    """Average of fn(select-half, eval-half) over both directions, at scale index i."""
    return 0.5 * (fn(x["A"][:, i], x["B"][:, i], x["totA"][i], x["totB"][i])
                  + fn(x["B"][:, i], x["A"][:, i], x["totB"][i], x["totA"][i]))


def main():
    plan = json.loads((C.RUNS / "plan.json").read_text(encoding="utf-8"))
    pilot = A.load("geoclip", "pilot")
    gap = A.load("geoclip", "gap")
    per = {}
    for p in plan:
        key = p["key"]
        if key not in gap or len(gap[key]["files"]) < 112 * 4:
            continue
        assert np.allclose(gap[key]["gps"], pilot[key]["gps"])
        im = A.Image_(pilot[key], TAU)
        im.lp.update({f: C.logsoftmax(s / TAU) for f, s in zip(gap[key]["files"], gap[key]["scores"])})
        masks = np.load(C.RUNS / "masks" / f"{key}.npz")
        blocks = np.load(C.RUNS / "gapfill" / f"{key}.npz")["blocks"]
        area = np.array([masks[f"r{k}"].mean() for k in range(3)] + [(blocks == j).mean() for j in range(4)])
        rec = dict(area=area / area.sum(), cue_area=float(area[:3].sum() / area.sum()))
        for name, seeds in HALVES.items():
            phi, tot = shapley(im, seeds)
            prof = np.array([im.profile(f) for f in phi])
            assert np.allclose(prof.sum(0), im.profile(tot))
            rec[{"full": "phi"}.get(name, name)] = prof
            rec[{"full": "total", "A": "totA", "B": "totB"}[name]] = im.profile(tot)
        per[key] = rec
    print(len(per), "photos with all coalitions scored", flush=True)
    cue = np.arange(N) < 3

    L = [f"# Gap filling: attacker-measured evidence of 3 LLM cues + 4 rest blocks (GeoCLIP, {len(per)} photos)\n",
         "Definitions in analyze_gapfill.py; exact 7-player Shapley, K = 4 inpaintings per coalition; selections "
         "cross-fitted between seed halves; 95% CIs bootstrap over photos.\n",
         "## 1  Measurement quality and where the evidence is\n",
         "| r km | photo total (nats) | split-half reliability, cues | reliability, blocks | LLM cue share of total | LLM cue share of area |",
         "|---|---|---|---|---|---|"]
    out = []
    for i, r in enumerate(R):
        row = dict(r=int(r))
        row["total"] = boot(per, lambda g: np.median([x["total"][i] for x in g]))
        for name, sel in (("rel_cue", cue), ("rel_block", ~cue)):
            row[name] = boot(per, lambda g: np.corrcoef(np.concatenate([x["A"][sel, i] for x in g]),
                                                        np.concatenate([x["B"][sel, i] for x in g]))[0, 1])
        row["cue_share"] = boot(per, lambda g: np.sum([x["phi"][cue, i].sum() for x in g])
                                / np.sum([x["total"][i] for x in g]))
        row["cue_area"] = boot(per, lambda g: np.mean([x["cue_area"] for x in g]))
        L.append(f"| {r} | {num(row['total'])} | {num(row['rel_cue'])} | {num(row['rel_block'])} | "
                 f"{pct(row['cue_share'])} | {pct(row['cue_area'])} |")
        out.append(row)

    L += ["\n## 2  Second-pass filter: evidence density above the photo's average\n",
          "| r km | LLM cues that pass | rest blocks that pass |",
          "|---|---|---|"]
    for i, r in enumerate(R):
        row = out[i]
        for name, sel in (("pass_cue", cue), ("pass_block", ~cue)):
            row[name] = boot(per, lambda g: np.mean([crossfit(x, i, lambda Ps, Pe, ts, te:
                                                              passes(Ps, x["area"], ts)[sel].mean()) for x in g]))
        L.append(f"| {r} | {pct(row['pass_cue'])} | {pct(row['pass_block'])} |")

    L += ["\n## 3  Coverage (share of the photo's evidence) and area of the selected set\n",
          "| r km | all LLM cues: coverage | area | LLM cues that pass: coverage | area | all players that pass: coverage | area |",
          "|---|---|---|---|---|---|---|"]
    sets = {"llm": lambda ok: cue, "llm_pass": lambda ok: cue & ok, "all_pass": lambda ok: ok}
    for i, r in enumerate(R):
        row = out[i]
        cells = []
        for name, pick in sets.items():
            def cov(g):
                top = np.sum([crossfit(x, i, lambda Ps, Pe, ts, te: Pe[pick(passes(Ps, x["area"], ts))].sum())
                              for x in g])
                return top / np.sum([0.5 * (x["totA"][i] + x["totB"][i]) for x in g])

            def ar(g):
                return np.mean([crossfit(x, i, lambda Ps, Pe, ts, te: x["area"][pick(passes(Ps, x["area"], ts))].sum())
                                for x in g])
            row[f"cov_{name}"], row[f"area_{name}"] = boot(per, cov), boot(per, ar)
            cells += [pct(row[f"cov_{name}"]), pct(row[f"area_{name}"])]
        L.append(f"| {r} | " + " | ".join(cells) + " |")

    L += ["\n## 4  Same area as the LLM cues: attacker-ranked players vs the LLM cues\n",
          "| r km | LLM cues: coverage | attacker-ranked, same area: coverage | difference | chance (= area) |",
          "|---|---|---|---|---|"]
    for i, r in enumerate(R):
        row = out[i]
        den = lambda g: np.sum([0.5 * (x["totA"][i] + x["totB"][i]) for x in g])  # noqa: E731
        rk = lambda g: np.sum([crossfit(x, i, lambda Ps, Pe, ts, te:  # noqa: E731
                                        ranked(Ps, Pe, x["area"], x["cue_area"])) for x in g]) / den(g)
        ll = lambda g: np.sum([0.5 * (x["A"][cue, i].sum() + x["B"][cue, i].sum()) for x in g]) / den(g)  # noqa: E731
        row["eq_rank"], row["eq_llm"] = boot(per, rk), boot(per, ll)
        row["eq_diff"] = boot(per, lambda g: rk(g) - ll(g))
        L.append(f"| {r} | {pct(row['eq_llm'])} | {pct(row['eq_rank'])} | "
                 f"{100 * row['eq_diff'][0]:+.0f} pts [{100 * row['eq_diff'][1]:+.0f}, {100 * row['eq_diff'][2]:+.0f}] | "
                 f"{pct(row['cue_area'])} |")

    (C.RUNS / "gapfill_shapley.json").write_text(json.dumps(
        {k: {kk: (vv.tolist() if hasattr(vv, "tolist") else vv) for kk, vv in v.items()} for k, v in per.items()}),
        encoding="utf-8")
    (C.RUNS / "analysis_gapfill.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (C.HERE / "ANALYSIS_gapfill.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
