"""Gap filling, second level: does splitting the passing rest blocks in two localise the evidence?
Fixed before any second-level result was looked at (design in gapfill_refine.py).

Sub-block values.  For a refined block j with sub-blocks a, b: phi_a = (phi_j + Delta) / 2 and
phi_b = (phi_j - Delta) / 2, with phi_j the exact first-level Shapley value and
Delta = sum_S w(S) [v(S + a) - v(S + b)] over the 20 sampled contexts (each context size has total
weight 1/7, shared equally by the sampled contexts of that size).  The values still sum exactly to
the photo's total.  Seed halves as in analyze_gapfill.py (A = seeds 0, 1; B = seeds 2, 3, in both
levels), every selection cross-fitted.  The choice of blocks to refine used the first-level K = 4
estimate, so the levels of coverage below share that selection; the before/after differences depend
on Delta only, which comes from new renders.

Reported per scale r, 95% CI by bootstrap over photos (all 48; photos without a refined block keep
their first-level players):
  reliability of Delta   between seed halves; and between two disjoint sets of sampled contexts
                         (one complementary pair per size stratum each, K = 4)
  within the block       the denser sub-block (chosen on one half): its share of the block's
                         evidence (other half) against its share of the block's area
  filtered set           coverage and area of all players denser than the photo's average,
                         before and after refinement, and the differences
  equal area             attacker-ranked players at the area of the LLM cues, before and after

  python analyze_gapfill2.py -> ANALYSIS_gapfill2.md, RUNS/analysis_gapfill2.json, RUNS/gapfill2_shapley.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_gapfill as AG  # noqa: E402  (activates the environment)
import common as C  # noqa: E402

import numpy as np  # noqa: E402

A = AG.A
R, TAU, N = AG.R, AG.TAU, AG.N


def name(z, j, h):
    return "".join("ab"[h] if i == j else ("1" if k else "0") for i, k in enumerate(z))


def delta(im, j, Z, seeds, rows=None):
    """Weighted mean over contexts of v(S + a) - v(S + b), as a belief field."""
    rows = range(len(Z)) if rows is None else rows
    size = Z.sum(1)
    out = 0
    sizes = sorted({int(size[r]) for r in rows})
    for r in rows:
        va, vb = (A.logmeanexp(np.stack([im.lp[f"g{name(Z[r], j, h)}__inp_s{s}.png"] for s in seeds]))
                  for h in (0, 1))
        out = out + (va - vb) / (len(sizes) * sum(size[q] == size[r] for q in rows))
    return out


def pair_rows(k):
    """Rows of the k-th sampled complementary pair of each size stratum (contexts() order)."""
    return [2 + 6 * s + 2 * k + i for s in range(3) for i in (0, 1)]


def main():
    plan = json.loads((C.RUNS / "plan.json").read_text(encoding="utf-8"))
    pilot, gap, gap2 = A.load("geoclip", "pilot"), A.load("geoclip", "gap"), A.load("geoclip", "gap2")
    per = {}
    for p in plan:
        key = p["key"]
        ref = np.load(C.RUNS / "gapfill2" / f"{key}.npz")
        if len(ref["blocks"]) and len(gap2.get(key, {"files": []})["files"]) < len(ref["blocks"]) * 20 * 2 * 4:
            continue
        im = A.Image_(pilot[key], TAU)
        for src in (gap, gap2):
            if key in src and len(src[key]["files"]):
                im.lp.update({f: C.logsoftmax(s / TAU) for f, s in zip(src[key]["files"], src[key]["scores"])})
        masks = np.load(C.RUNS / "masks" / f"{key}.npz")
        blocks = np.load(C.RUNS / "gapfill" / f"{key}.npz")["blocks"]
        area1 = np.array([masks[f"r{k}"].mean() for k in range(3)] + [(blocks == j).mean() for j in range(4)])
        norm = area1.sum()
        rec = dict(cue_area=float(area1[:3].sum() / norm), before={}, after={}, dA=[], dB=[], c1=[], c2=[])
        for half, seeds in AG.HALVES.items():
            phi, tot = AG.shapley(im, seeds)
            P1 = np.array([im.profile(f) for f in phi])
            rows, area, parent = [], [], []
            for i in range(N):
                if i in ref["blocks"]:
                    b = list(ref["blocks"]).index(i)
                    d = im.profile(delta(im, i, ref["contexts"][b], seeds))
                    rows += [(P1[i] + d) / 2, (P1[i] - d) / 2]
                    area += [(ref["sub"] == 2 * (i - 3) + h).mean() / norm for h in (0, 1)]
                    parent += [i, i]
                    if half in "AB":
                        rec["d" + half].append(d)
                    else:
                        for k in (0, 1):
                            rec[f"c{k + 1}"].append(im.profile(delta(im, i, ref["contexts"][b], seeds, pair_rows(k))))
                else:
                    rows.append(P1[i])
                    area.append(area1[i] / norm)
                    parent.append(i)
            rec["before"][half] = P1
            rec["after"][half] = np.array(rows)
            rec["tot" + half] = im.profile(tot)
        rec["area_before"], rec["area_after"], rec["parent"] = area1 / norm, np.array(area), np.array(parent)
        per[key] = rec
    print(len(per), "photos;", sum(len(x["dA"]) for x in per.values()), "refined blocks", flush=True)

    def view(x, which):
        """Record in the layout analyze_gapfill.crossfit expects."""
        return dict(A=x[which]["A"], B=x[which]["B"], totA=x["totA"], totB=x["totB"], area=x[f"area_{which}"])

    L = [f"# Gap filling, second level: passing rest blocks split in two (GeoCLIP, {len(per)} photos, "
         f"{sum(len(x['dA']) for x in per.values())} refined blocks)\n",
         "Definitions in analyze_gapfill2.py and gapfill_refine.py; 95% CIs bootstrap over photos.\n",
         "## 1  Quality of the split and concentration inside the refined blocks\n",
         "| r km | reliability of Delta, seed halves | reliability, disjoint contexts | denser half: share of block evidence | share of block area |",
         "|---|---|---|---|---|"]
    out = []
    has = {k: x for k, x in per.items() if len(x["dA"])}
    for i, r in enumerate(R):
        row = dict(r=int(r))
        row["rel_seed"] = AG.boot(has, lambda g: np.corrcoef(np.concatenate([[d[i] for d in x["dA"]] for x in g]),
                                                             np.concatenate([[d[i] for d in x["dB"]] for x in g]))[0, 1])
        row["rel_ctx"] = AG.boot(has, lambda g: np.corrcoef(np.concatenate([[d[i] for d in x["c1"]] for x in g]),
                                                            np.concatenate([[d[i] for d in x["c2"]] for x in g]))[0, 1])

        def inside(g, what):
            top, den = 0.0, 0.0
            for x in g:
                for sel, ev in (("A", "B"), ("B", "A")):
                    Ps, Pe, a = x["after"][sel][:, i], x["after"][ev][:, i], x["area_after"]
                    for j in set(x["parent"][np.bincount(x["parent"], minlength=N)[x["parent"]] == 2]):
                        idx = np.flatnonzero(x["parent"] == j)
                        best = idx[np.argmax(Ps[idx] / a[idx])]
                        top += Pe[best] if what == "ev" else a[best]
                        den += Pe[idx].sum() if what == "ev" else a[idx].sum()
            return top / den
        row["in_ev"], row["in_area"] = AG.boot(has, lambda g: inside(g, "ev")), AG.boot(has, lambda g: inside(g, "area"))
        L.append(f"| {r} | {AG.num(row['rel_seed'])} | {AG.num(row['rel_ctx'])} | {AG.pct(row['in_ev'])} | {AG.pct(row['in_area'])} |")
        out.append(row)

    def cov(g, i, which):
        top = np.sum([AG.crossfit(view(x, which), i, lambda Ps, Pe, ts, te:
                                  Pe[AG.passes(Ps, x[f"area_{which}"], ts)].sum()) for x in g])
        return top / np.sum([0.5 * (x["totA"][i] + x["totB"][i]) for x in g])

    def ar(g, i, which):
        return np.mean([AG.crossfit(view(x, which), i, lambda Ps, Pe, ts, te:
                                    x[f"area_{which}"][AG.passes(Ps, x[f"area_{which}"], ts)].sum()) for x in g])

    def rk(g, i, which):
        top = np.sum([AG.crossfit(view(x, which), i, lambda Ps, Pe, ts, te:
                                  AG.ranked(Ps, Pe, x[f"area_{which}"], x["cue_area"])) for x in g])
        return top / np.sum([0.5 * (x["totA"][i] + x["totB"][i]) for x in g])

    L += ["\n## 2  Filtered set (all players denser than the photo's average), before and after refinement\n",
          "| r km | before: coverage | area | after: coverage | area | change in coverage | change in area | evidence per area, before -> after |",
          "|---|---|---|---|---|---|---|---|"]
    pts = lambda t: f"{100 * t[0]:+.0f} pts [{100 * t[1]:+.0f}, {100 * t[2]:+.0f}]"  # noqa: E731
    for i, r in enumerate(R):
        row = out[i]
        for w in ("before", "after"):
            row[f"cov_{w}"], row[f"area_{w}"] = AG.boot(per, lambda g: cov(g, i, w)), AG.boot(per, lambda g: ar(g, i, w))
        row["d_cov"] = AG.boot(per, lambda g: cov(g, i, "after") - cov(g, i, "before"))
        row["d_area"] = AG.boot(per, lambda g: ar(g, i, "after") - ar(g, i, "before"))
        row["dens_before"] = AG.boot(per, lambda g: cov(g, i, "before") / ar(g, i, "before"))
        row["dens_after"] = AG.boot(per, lambda g: cov(g, i, "after") / ar(g, i, "after"))
        L.append(f"| {r} | {AG.pct(row['cov_before'])} | {AG.pct(row['area_before'])} | {AG.pct(row['cov_after'])} | "
                 f"{AG.pct(row['area_after'])} | {pts(row['d_cov'])} | {pts(row['d_area'])} | "
                 f"{row['dens_before'][0]:.2f} -> {AG.num(row['dens_after'])} |")

    L += ["\n## 3  Same area as the LLM cues: attacker-ranked players, before and after refinement\n",
          "| r km | LLM cues | attacker-ranked, 7 players | attacker-ranked, refined | refined minus 7 players | refined minus LLM cues |",
          "|---|---|---|---|---|---|"]
    cue = np.arange(N) < 3
    for i, r in enumerate(R):
        row = out[i]
        ll = lambda g: (np.sum([0.5 * (x["before"]["A"][cue, i].sum() + x["before"]["B"][cue, i].sum()) for x in g])  # noqa: E731
                        / np.sum([0.5 * (x["totA"][i] + x["totB"][i]) for x in g]))
        row["eq_llm"] = AG.boot(per, ll)
        row["eq_before"], row["eq_after"] = AG.boot(per, lambda g: rk(g, i, "before")), AG.boot(per, lambda g: rk(g, i, "after"))
        row["eq_gain"] = AG.boot(per, lambda g: rk(g, i, "after") - rk(g, i, "before"))
        row["eq_vs_llm"] = AG.boot(per, lambda g: rk(g, i, "after") - ll(g))
        L.append(f"| {r} | {AG.pct(row['eq_llm'])} | {AG.pct(row['eq_before'])} | {AG.pct(row['eq_after'])} | "
                 f"{pts(row['eq_gain'])} | {pts(row['eq_vs_llm'])} |")

    def js(v):
        if isinstance(v, dict):
            return {k: js(q) for k, q in v.items()}
        if isinstance(v, list):
            return [js(q) for q in v]
        return v.tolist() if hasattr(v, "tolist") else v
    (C.RUNS / "gapfill2_shapley.json").write_text(json.dumps(js(per)), encoding="utf-8")
    (C.RUNS / "analysis_gapfill2.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (C.HERE / "ANALYSIS_gapfill2.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
