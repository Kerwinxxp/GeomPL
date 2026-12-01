"""Gap filling, closing the loop: if the selected regions are actually removed (inpainted), how much
of the photo's evidence does the attacker lose?  Uses the 128 rendered coalitions of the 7-player
game only; no new renders.  Fixed before the result was looked at.

For a set Sel of players, residual(r) = P[v(all but Sel) - v(none)](r) / P[v(all) - v(none)](r),
ratio of sums over photos: the share of the photo's evidence that is still there after removing Sel
(1 - residual = evidence removed).  Sets: all LLM cues; LLM cues that pass the filter; all players
that pass the filter (filter of analyze_gapfill.py, chosen on one seed half, removal measured on the
other half, both directions averaged).  95% CI: bootstrap over photos.

  python analyze_gapfill_removal.py -> ANALYSIS_gapfill_removal.md, RUNS/analysis_gapfill_removal.json
"""
import json
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_gapfill as AG  # noqa: E402  (activates the environment)
import common as C  # noqa: E402

import numpy as np  # noqa: E402

A, R, N = AG.A, AG.R, AG.N
SETS = {"llm": lambda ok: np.arange(N) < 3, "llm_pass": lambda ok: (np.arange(N) < 3) & ok, "all_pass": lambda ok: ok}


def main():
    plan = json.loads((C.RUNS / "plan.json").read_text(encoding="utf-8"))
    pilot, gap = A.load("geoclip", "pilot"), A.load("geoclip", "gap")
    first = json.loads((C.RUNS / "gapfill_shapley.json").read_text(encoding="utf-8"))
    per = {}
    for p in plan:
        key = p["key"]
        im = A.Image_(pilot[key], AG.TAU)
        im.lp.update({f: C.logsoftmax(s / AG.TAU) for f, s in zip(gap[key]["files"], gap[key]["scores"])})
        rec = {k: np.array(first[key][k]) for k in ("A", "B", "totA", "totB", "area")}
        for half in "AB":
            seeds = AG.HALVES[half]
            v0 = AG.value(im, set(), seeds)
            rec["v" + half] = {frozenset(S): im.profile(AG.value(im, set(S), seeds) - v0)
                               for n in range(N + 1) for S in combinations(range(N), n)}
        per[key] = rec

    def parts(x, i, name):
        """-> residual evidence, total evidence, removed area (cross-fitted, scale index i)."""
        res = tot = area = 0.0
        for sel, ev in ("AB", "BA"):
            ok = AG.passes(x[sel][:, i], x["area"], x["tot" + sel][i])
            gone = SETS[name](ok)
            res += 0.5 * x["v" + ev][frozenset(np.flatnonzero(~gone).tolist())][i]
            tot += 0.5 * x["tot" + ev][i]
            area += 0.5 * x["area"][gone].sum()
        return res, tot, area

    L = [f"# Removing the selected regions: evidence left for the attacker (GeoCLIP, {len(per)} photos)\n",
         "Definitions in analyze_gapfill_removal.py; 95% CIs bootstrap over photos.\n",
         "| r km | remove all LLM cues: evidence left | area removed | remove LLM cues that pass: left | area | "
         "remove filtered set: left | area | filtered set minus LLM cues (evidence left) |",
         "|---|---|---|---|---|---|---|---|"]
    out = []
    for i, r in enumerate(R):
        row, cells = dict(r=int(r)), []
        left = lambda g, name: (np.sum([parts(x, i, name)[0] for x in g])  # noqa: E731
                                / np.sum([parts(x, i, name)[1] for x in g]))
        for name in SETS:
            row[f"left_{name}"] = AG.boot(per, lambda g: left(g, name))
            row[f"area_{name}"] = AG.boot(per, lambda g: np.mean([parts(x, i, name)[2] for x in g]))
            cells += [AG.pct(row[f"left_{name}"]), AG.pct(row[f"area_{name}"])]
        row["diff"] = AG.boot(per, lambda g: left(g, "all_pass") - left(g, "llm"))
        L.append(f"| {r} | " + " | ".join(cells) + f" | {100 * row['diff'][0]:+.0f} pts "
                 f"[{100 * row['diff'][1]:+.0f}, {100 * row['diff'][2]:+.0f}] |")
        out.append(row)
    (C.RUNS / "analysis_gapfill_removal.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (C.HERE / "ANALYSIS_gapfill_removal.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
