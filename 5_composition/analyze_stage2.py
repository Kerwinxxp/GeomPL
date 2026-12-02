"""Cue composition, stage 2: photos with 2 to 5 sensitive cues - does the dilution deepen with the number of cues?

Decided with the user on 2026-10-24 after stage 1 (two cues: decoys slope ~0.8, true cues ~0.75).  Fixed before any
number was computed.  Same definitions as analyze_stage1.py (decoys) and analyze_original.py (true cues), for n cues:

A  Decoys of the mechanism (single-cue releases, render_single.py; n releases per eps and draw)
     F_all = log q(full release) - log q(R);  F_k = log q(single-cue release k) - log q(R);  S = sum_k F_k
     slope and R^2 of F_all on S over the candidates; L_all, L_S = L(S), sum_k L_k (mean-pair mPL); the same for
     the largest pair.  Per photo and eps: mean over the 4 draws.
B  True cues of the original photo (step-2 coalition scores, other players kept)
     E_all = v(all cues present) - v(no cue present);  E_k = v(only cue k present) - v(no cue present);  S = sum_k E_k
     slope and R^2 of E_all on S; L_all, L_S, sum_k L_k; redundancy = (mean_k L_k) / L_all, how much of the joint
     evidence one cue alone carries.
Grouped by n = 2 (stage-1 photos, recomputed with this code), 3, 4, 5, and pooled 3-5.  Over photos: median
[quartiles]; mean slope with its 95% bootstrap interval (2000 resamples, seed 0) per group.
Trend: Spearman rank correlation of the per-photo slope with n (photos with 2-5 cues), with a bootstrap interval.
Hypotheses before the run: (i) the dilution deepens with n (slope falls with n) - what a shared-capacity attacker
embedding predicts; (ii) alternatively the slope is a per-pair constant and does not depend on n.
Figure: slope against n for the decoys (eps 0.05 and 10) and the true cues; and the over-statement of the sum,
L_all / sum_k L_k, against n.

  <uv python 3.12> analyze_stage2.py   -> ANALYSIS_stage2.md, stage2_stats.json, fig_stage2.png / .pdf
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
import analyze_stage1 as A1  # noqa: E402  (activates streetclip; TAU, R, NR, RUNS, read, fields helpers)
import analyze_original as AO  # noqa: E402

import numpy as np  # noqa: E402

from cue_table import TABLE  # noqa: E402

RUNS, RUNS_A, TAU, R, NR = A1.RUNS, A1.RUNS_A, A1.TAU, A1.R, A1.NR
RESAMPLES, SEED = 2000, 0
EPS_SHOW = (0.05, 1, 10)


def geometry(gps, kind):
    D = A1.C.pairwise_km(gps)
    ia, ib = np.triu_indices(len(D), k=1)
    rings = np.array([[k == f"ring{r}" for k in kind[:NR]] for r in R])
    return D[ia, ib] / 1000.0, ia, ib, rings


def fit(Fa, S):
    A = np.stack([S, np.ones_like(S)], 1)
    (b, a), *_ = np.linalg.lstsq(A, Fa, rcond=None)
    ss = ((Fa - Fa.mean()) ** 2).sum()
    return float(b), float(1 - ((Fa - b * S - a) ** 2).sum() / ss) if ss > 0 else np.nan


def decoys(key):
    z = np.load(RUNS / "scores" / f"{key}.npz")
    za = np.load(RUNS_A / "protect_a_loc200_scores" / f"{key}.npz")
    lp = {f: A1.C.logsoftmax(s / TAU) for f, s in zip(z["files"], z["scores"])}
    lpa = {f: A1.C.logsoftmax(s / TAU) for f, s in zip(za["files"], za["scores"])}
    meta = json.loads((RUNS / key / "meta.json").read_text(encoding="utf-8"))
    n = len(meta["cues"])
    d, ia, ib, rings = geometry(z["gps"], list(z["kind"]))
    cells = {}
    for name, m in meta["releases"].items():
        c = cells.setdefault((meta["eps"].index(m["eps"]), m["draw"]), [lpa[m["full"]] - lpa["ref.png"], [None] * n])
        c[1][m["cue"]] = lp[name] - lp["ref.png"]
    E, draws = len(meta["eps"]), meta["draws"]
    res = {k: np.zeros((E, draws)) for k in ("slope", "r2", "L_all", "L_S", "L_sumk", "M_all", "M_S", "M_sumk")}
    for (i, r), (Fa, Fk) in cells.items():
        assert all(f is not None for f in Fk), key
        S = sum(Fk)
        res["slope"][i, r], res["r2"][i, r] = fit(Fa, S)
        La, Ma, _ = A1.read(Fa, d, ia, ib, rings)
        LS, MS, _ = A1.read(S, d, ia, ib, rings)
        Lk = [A1.read(f, d, ia, ib, rings)[:2] for f in Fk]
        res["L_all"][i, r], res["L_S"][i, r], res["L_sumk"][i, r] = La, LS, sum(x for x, _ in Lk)
        res["M_all"][i, r], res["M_S"][i, r], res["M_sumk"][i, r] = Ma, MS, sum(y for _, y in Lk)
    out = dict(eps=meta["eps"], n=n)
    for k, v in res.items():
        out[k] = v.mean(1).tolist()
    out["ratio_S"] = (res["L_all"] / res["L_S"]).mean(1).tolist()
    out["ratio_sumk"] = (res["L_all"] / res["L_sumk"]).mean(1).tolist()
    out["ratio_M"] = (res["M_all"] / res["M_S"]).mean(1).tolist()
    return out


def true_cues(key):
    m = np.load(TABLE / "masks" / f"{key}.npz")
    sel = [int(x) for x in np.flatnonzero(m["selected"])]
    n_players = len(m["selected"])
    lp, kind, gps = AO.beliefs(key)
    d, ia, ib, rings = geometry(gps, kind)
    others = set(range(n_players)) - set(sel)
    bits = lambda keep: "".join("1" if p in keep else "0" for p in range(n_players))  # noqa: E731
    none = lp[bits(others)]
    Ea = lp["original"] - none
    Ek = [lp[bits(others | {k})] - none for k in sel]
    S = sum(Ek)
    b, r2 = fit(Ea, S)
    La = A1.read(Ea, d, ia, ib, rings)[0]
    LS = A1.read(S, d, ia, ib, rings)[0]
    Lk = [A1.read(e, d, ia, ib, rings)[0] for e in Ek]
    return dict(n=len(sel), slope=b, r2=r2, L_all=La, L_S=LS, L_sumk=float(sum(Lk)), ratio_S=La / LS,
                ratio_sumk=La / sum(Lk), redundancy=float(np.mean(Lk)) / La)


def ci(X, idx):
    b = np.nanmean(X[idx], 1)
    return float(np.nanmean(X)), float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))


def spearman(x, y):
    from scipy.stats import spearmanr          # average ranks for the ties in n
    return float(spearmanr(x, y).statistic)


def main():
    from render_single import photos
    ps = [p for p in photos((2, 3, 4, 5)) if (RUNS / "scores" / f"{p['key']}.npz").exists()]
    rows = [dict(key=p["key"], decoys=decoys(p["key"]), true=true_cues(p["key"])) for p in ps]
    eps = rows[0]["decoys"]["eps"]
    ns = np.array([r["decoys"]["n"] for r in rows])
    for r in rows:
        assert r["decoys"]["n"] == r["true"]["n"], r["key"]
    rng = np.random.default_rng(SEED)
    groups = [(f"{n} cues", ns == n) for n in (2, 3, 4, 5) if (ns == n).any()] + [("3-5 cues pooled", ns >= 3)]
    med = lambda X: f"{np.nanmedian(X):.2f} [{np.nanpercentile(X, 25):.2f}, {np.nanpercentile(X, 75):.2f}]"  # noqa: E731
    L = [f"# Cue composition, stage 2: {len(rows)} photos with 2-5 cues ({', '.join(f'{(ns == n).sum()} with {n}' for n in (2, 3, 4, 5))})\n",
         "Definitions in analyze_stage2.py.  Median [quartiles] over photos; mean slope [95% bootstrap].\n",
         "## A  Decoys of the mechanism: full release against the sum of the single-cue releases\n",
         "| group | eps | slope | mean slope [95%] | photos slope < 1 | R^2 | L_all | L(S) | sum_k L_k | L_all / L(S) | L_all / sum_k L_k | max-pair M_all / M(S) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    fig = {"decoys": {}, "true": {}}
    for name, sel in groups:
        sub = [r["decoys"] for r, s in zip(rows, sel) if s]
        idx = rng.integers(0, len(sub), (RESAMPLES, len(sub)))
        for e in EPS_SHOW:
            i = eps.index(e)
            g = lambda k: np.array([r[k][i] for r in sub])  # noqa: E731
            m, lo, hi = ci(g("slope"), idx)
            L.append(f"| {name} | {e:g} | {med(g('slope'))} | {m:.2f} [{lo:.2f}, {hi:.2f}] | {int(np.sum(g('slope') < 1))} / {len(sub)} | "
                     f"{med(g('r2'))} | {np.median(g('L_all')):.2f} | {np.median(g('L_S')):.2f} | {np.median(g('L_sumk')):.2f} | "
                     f"{med(g('ratio_S'))} | {med(g('ratio_sumk'))} | {med(g('ratio_M'))} |")
            fig["decoys"].setdefault(e, {})[name] = (g("slope"), g("ratio_sumk"))
    L += ["", "## B  True cues of the original photo: all cues present against the sum of each alone (other players kept)\n",
          "| group | slope | mean slope [95%] | photos slope < 1 | R^2 | L_all | L(S) | sum_k L_k | L_all / L(S) | L_all / sum_k L_k | one cue alone / all together |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, sel in groups:
        sub = [r["true"] for r, s in zip(rows, sel) if s]
        idx = rng.integers(0, len(sub), (RESAMPLES, len(sub)))
        g = lambda k: np.array([r[k] for r in sub])  # noqa: E731
        m, lo, hi = ci(g("slope"), idx)
        L.append(f"| {name} | {med(g('slope'))} | {m:.2f} [{lo:.2f}, {hi:.2f}] | {int(np.sum(g('slope') < 1))} / {len(sub)} | "
                 f"{med(g('r2'))} | {np.median(g('L_all')):.2f} | {np.median(g('L_S')):.2f} | {np.median(g('L_sumk')):.2f} | "
                 f"{med(g('ratio_S'))} | {med(g('ratio_sumk'))} | {med(g('redundancy'))} |")
        fig["true"][name] = (g("slope"), g("ratio_sumk"), g("redundancy"))
    L += ["", "## Trend with the number of cues (photos with 2-5 cues)\n"]
    idx = rng.integers(0, len(rows), (RESAMPLES, len(rows)))
    for label, x in (("decoys, eps 0.05", np.array([r["decoys"]["slope"][eps.index(0.05)] for r in rows])),
                     ("decoys, eps 10", np.array([r["decoys"]["slope"][eps.index(10)] for r in rows])),
                     ("true cues", np.array([r["true"]["slope"] for r in rows]))):
        rho = spearman(ns, x)
        b = np.array([spearman(ns[i], x[i]) for i in idx[:500]])
        L.append(f"- slope against n, {label}: Spearman {rho:+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]")
    L += ["", "Hypotheses before the run: (i) slope falls with n; (ii) slope constant in n."]
    (HERE / "ANALYSIS_stage2.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (HERE / "stage2_stats.json").write_text(json.dumps(rows), encoding="utf-8")
    print("\n".join(L))
    figure(fig, groups)


def figure(fd, groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plotstyle as P
    P.apply_style(paper=True)
    names = [g for g, _ in groups if g.endswith("cues") and g[0].isdigit()]
    x = np.array([int(g[0]) for g in names])
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.7))
    series = [("decoys, ε 0.05", lambda g: fd["decoys"][0.05][g], P.ORANGE, "--"),
              ("decoys, ε 10", lambda g: fd["decoys"][10][g], P.RED, "-"),
              ("true cues of the original", lambda g: fd["true"][g], P.BLUE, "-")]
    for ax, col_i, ylabel in ((axs[0], 0, "slope: joint field on the sum of single-cue fields"),
                              (axs[1], 1, "L_all / Σ_k L_k  (joint over sum of single-cue mPL)")):
        for name, get, col, ls in series:
            vals = [get(g)[col_i] for g in names]
            m = np.array([np.nanmedian(v) for v in vals])
            lo, hi = np.array([np.nanpercentile(v, 25) for v in vals]), np.array([np.nanpercentile(v, 75) for v in vals])
            ax.fill_between(x, lo, hi, color=col, alpha=0.1, lw=0)
            ax.plot(x, m, color=col, ls=ls, lw=2.2, marker="o", ms=5, label=name)
        ax.axhline(1, color=P.INK, lw=1.1, ls=":")
        ax.set_xticks(x)
        ax.set_xlabel("number of sensitive cues in the photo", fontsize=10.5)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.grid(color="#ECEFF1", lw=0.6)
        ax.set_axisbelow(True)
    axs[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Composition against the number of cues (median, quartile band; dotted = additive)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        P.save(fig, str(HERE / f"fig_stage2.{ext}"), dpi=180)


if __name__ == "__main__":
    main()
