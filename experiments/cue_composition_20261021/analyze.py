"""Cue composition, stage 1: does the leakage of mechanism A add over the two cues of a photo?

Fixed before any number was computed (2026-10-21).  Attacker, candidate set and tau as protect_a_analyze.py:
  q = softmax(GeoCLIP score / 1.33) over the photo's candidate set; prior = belief on the reference R.
  F_all(c)  = log q(full release)(c) - log q(R)(c)            the field of the full release (both cues at their decoys)
  F_k(c)    = log q(single-cue release k)(c) - log q(R)(c)    cue k at its decoy, the other cue as in R
  S(c)      = F_1(c) + F_2(c)                                 what the full release would read if the cues added
  I(c)      = F_all(c) - S(c)                                 the interaction
If the attacker read the two cues as conditionally independent evidence, F_all = S exactly.

Readings, per photo, eps and draw (same draw = same decoys as the full release):
  1  field additivity: ordinary least squares of F_all on S over the candidates: slope, R^2; and the relative size of
     the interaction, rms(I) / rms(S).  Slope 1 and R^2 near 1 = additive; slope < 1 sub-additive (the cues dilute or
     cancel each other), > 1 super-additive.
  2  mPL (mean over candidate pairs of |F(a) - F(b)| / d, nats / 1000 km, as protect_a_analyze.py) of three fields:
     L_all = L(F_all), L_sum = L(S), and the sum of the single-cue mPLs L_1 + L_2.  L_all / L_sum is the interaction in
     mPL terms (1 = additive); L_sum / (L_1 + L_2) <= 1 always (triangle inequality) and is the norm effect only.
     The same for the largest pair (max over pairs).
  3  by scale: signed evidence E_r = F(true) - mean F(ring r) for F_all and S, r = 1 ... 3000 km; their difference is
     the interaction at scale r.
Per photo and eps: mean over the 4 draws.  Over photos: median [quartiles]; photos with slope < 1; and a 95%
bootstrap interval (2000 resamples, seed 0) of the mean slope and of the mean L_all / L_sum.
Prediction written before the run: sub-additive (slope < 1, L_all / L_sum < 1), more so at large eps; near eps 0.05
all fields are small and the fit is noisy.
Figure: slope and L_all / L_sum against eps (median, quartile band).  Post-hoc analyses (e.g. by cue-type pair) are
labelled as such when added.

  <uv python 3.12> analyze.py   -> ANALYSIS_stage1.md, stage1_stats.json, fig_stage1.png / .pdf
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
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from segment import RUNS as RUNS_A  # noqa: E402

RUNS = Path(os.environ.get("GEOBAYES_RUNS", "D:/GeoBayes_runs")) / "cue_composition_20261021"
TAU = 1.33
R = np.array(C.RADII)
NR = 1 + len(C.RADII) * C.BEARINGS
RESAMPLES, SEED = 2000, 0


def fields(key):
    """-> eps list, kind, D (km), and per (eps index, draw): F_all, F_1, F_2 over the candidates."""
    z = np.load(RUNS / "scores" / f"{key}.npz")
    za = np.load(RUNS_A / "protect_a_loc200_scores" / f"{key}.npz")
    assert np.allclose(z["gps"], za["gps"]), key
    lp = {f: C.logsoftmax(s / TAU) for f, s in zip(z["files"], z["scores"])}
    lpa = {f: C.logsoftmax(s / TAU) for f, s in zip(za["files"], za["scores"])}
    meta = json.loads((RUNS / key / "meta.json").read_text(encoding="utf-8"))
    out = {}
    for name, m in meta["releases"].items():
        i, r = meta["eps"].index(m["eps"]), m["draw"]
        if (i, r) not in out:
            out[(i, r)] = [lpa[m["full"]] - lpa["ref.png"], None, None]
        out[(i, r)][1 + m["cue"]] = lp[name] - lp["ref.png"]
    assert all(v[1] is not None and v[2] is not None for v in out.values()), key
    return meta["eps"], list(z["kind"]), C.pairwise_km(z["gps"]), out, meta


def read(F, d, ia, ib, rings):
    gap = np.abs(F[ia] - F[ib])
    return float((gap / d).mean()), float((gap / d).max()), [float(F[0] - F[:NR][m].mean()) for m in rings]


def analyse(key):
    eps, kind, D, out, meta = fields(key)
    ia, ib = np.triu_indices(len(D), k=1)
    d = D[ia, ib] / 1000.0
    rings = np.array([[k == f"ring{r}" for k in kind[:NR]] for r in R])
    n, draws = len(eps), meta["draws"]
    res = {k: np.zeros((n, draws)) for k in ("slope", "r2", "rel", "L_all", "L_sum", "L_1", "L_2", "M_all", "M_sum", "M_1", "M_2")}
    E_all, E_sum = np.zeros((n, draws, len(R))), np.zeros((n, draws, len(R)))
    for (i, r), (Fa, F1, F2) in out.items():
        S = F1 + F2
        A = np.stack([S, np.ones_like(S)], 1)
        (b, a), *_ = np.linalg.lstsq(A, Fa, rcond=None)
        pred = b * S + a
        ss = ((Fa - Fa.mean()) ** 2).sum()
        res["slope"][i, r], res["r2"][i, r] = b, 1 - ((Fa - pred) ** 2).sum() / ss if ss > 0 else np.nan
        res["rel"][i, r] = np.sqrt(((Fa - S) ** 2).mean()) / np.sqrt((S ** 2).mean())
        for tag, F in (("all", Fa), ("sum", S), ("1", F1), ("2", F2)):
            L, M, E = read(F, d, ia, ib, rings)
            res[f"L_{tag}"][i, r], res[f"M_{tag}"][i, r] = L, M
            if tag == "all":
                E_all[i, r] = E
            elif tag == "sum":
                E_sum[i, r] = E
    row = dict(key=key, eps=eps, cues=meta["cues"], decoy_km=[np.mean([m["decoy_km"] for m in meta["releases"].values()
                                                                      if m["eps"] == e]) for e in eps])
    for k, v in res.items():
        row[k] = np.nanmean(v, 1).tolist()
    row["ratio_L"] = (res["L_all"] / res["L_sum"]).mean(1).tolist()
    row["norm_L"] = (res["L_sum"] / (res["L_1"] + res["L_2"])).mean(1).tolist()
    row["ratio_M"] = (res["M_all"] / res["M_sum"]).mean(1).tolist()
    row["E_all"], row["E_sum"] = E_all.mean(1).tolist(), E_sum.mean(1).tolist()
    return row


def main():
    from render_single import photos
    rows = [analyse(p["key"]) for p in photos() if (RUNS / "scores" / f"{p['key']}.npz").exists()]
    n, eps = len(rows), rows[0]["eps"]
    G = lambda k: np.array([r[k] for r in rows], float)  # noqa: E731
    idx = np.random.default_rng(SEED).integers(0, n, (RESAMPLES, n))
    q = lambda X, p: np.nanpercentile(X, p, 0)  # noqa: E731
    med = lambda X: np.nanmedian(X, 0)  # noqa: E731

    def ci(X):
        b = np.nanmean(X[idx], 1)
        return np.nanmean(X, 0), np.nanpercentile(b, 2.5, 0), np.nanpercentile(b, 97.5, 0)
    sl, r2, rel, rL, nL, rM = G("slope"), G("r2"), G("rel"), G("ratio_L"), G("norm_L"), G("ratio_M")
    L = [f"# Cue composition, stage 1: {n} two-cue photos, loc200 run, 4 draws per eps\n",
         "Does the full release read as the sum of the two single-cue releases?  Definitions in analyze.py.  "
         "Per photo: mean over draws; over photos: median [quartiles] unless stated.\n",
         "## 1  Field additivity: F_all regressed on S = F_1 + F_2 over the candidates\n",
         "| eps | decoy distance (km) | slope | mean slope [95% bootstrap] | photos with slope < 1 | R^2 | rms(I) / rms(S) |",
         "|---|---|---|---|---|---|---|"]
    m_sl, lo_sl, hi_sl = ci(sl)
    for i, e in enumerate(eps):
        L.append(f"| {e:g} | {med(G('decoy_km'))[i]:,.0f} | {med(sl)[i]:.2f} [{q(sl, 25)[i]:.2f}, {q(sl, 75)[i]:.2f}] | "
                 f"{m_sl[i]:.2f} [{lo_sl[i]:.2f}, {hi_sl[i]:.2f}] | {int(np.sum(sl[:, i] < 1))} / {n} | "
                 f"{med(r2)[i]:.2f} [{q(r2, 25)[i]:.2f}, {q(r2, 75)[i]:.2f}] | {med(rel)[i]:.2f} |")
    L += ["", "## 2  mPL of the three fields (nats / 1000 km)\n",
          "| eps | L_all | L_sum = L(F_1 + F_2) | L_1 + L_2 | L_all / L_sum | mean [95% bootstrap] | L_sum / (L_1 + L_2) | "
          "max-pair: M_all / M_sum |", "|---|---|---|---|---|---|---|---|"]
    m_r, lo_r, hi_r = ci(rL)
    for i, e in enumerate(eps):
        L.append(f"| {e:g} | {med(G('L_all'))[i]:.2f} | {med(G('L_sum'))[i]:.2f} | {med(G('L_1') + G('L_2'))[i]:.2f} | "
                 f"{med(rL)[i]:.2f} [{q(rL, 25)[i]:.2f}, {q(rL, 75)[i]:.2f}] | {m_r[i]:.2f} [{lo_r[i]:.2f}, {hi_r[i]:.2f}] | "
                 f"{med(nL)[i]:.2f} | {med(rM)[i]:.2f} |")
    L += ["", "## 3  By scale: signed evidence E_r = F(true) - mean F(ring r), median over photos (nats)\n",
          "| eps | field | " + " | ".join(f"{r:g} km" for r in R) + " |", "|---|---|" + "---|" * len(R)]
    Ea, Es = G("E_all"), G("E_sum")
    for i, e in enumerate(eps):
        if e in (0.05, 1, 10):
            L.append(f"| {e:g} | F_all | " + " | ".join(f"{v:+.2f}" for v in med(Ea)[i]) + " |")
            L.append(f"| {e:g} | S | " + " | ".join(f"{v:+.2f}" for v in med(Es)[i]) + " |")
            L.append(f"| {e:g} | interaction | " + " | ".join(f"{v:+.2f}" for v in med(Ea - Es)[i]) + " |")
    L += ["", f"Prediction before the run: sub-additive (slope < 1, L_all / L_sum < 1), more so at large eps.  "
          f"At eps 10: slope {med(sl)[-1]:.2f}, L_all / L_sum {med(rL)[-1]:.2f}; mean slope interval "
          f"{'excludes' if hi_sl[-1] < 1 or lo_sl[-1] > 1 else 'includes'} 1."]
    (HERE / "ANALYSIS_stage1.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (HERE / "stage1_stats.json").write_text(json.dumps(rows), encoding="utf-8")
    print("\n".join(L))
    figure(eps, sl, rL, n)


def figure(eps, sl, rL, n):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(C.ROOT))
    from belief_elicit import plotstyle as P
    P.apply_style(paper=True)
    x = np.array(eps, float)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, X, name, col in zip(axs, (sl, rL), ("slope of F_all on F_1 + F_2", "mPL ratio  L_all / L(F_1 + F_2)"), (P.BLUE, P.GREEN)):
        ax.fill_between(x, np.nanpercentile(X, 25, 0), np.nanpercentile(X, 75, 0), color=col, alpha=0.15, lw=0)
        ax.plot(x, np.nanmedian(X, 0), color=col, lw=2.4, marker="o", ms=5)
        ax.axhline(1, color=P.INK, lw=1.2, ls="--")
        ax.annotate("additive (= 1)", (x[-1], 1), xytext=(0, 4), textcoords="offset points", ha="right", fontsize=9, color=P.INK)
        ax.set_xlim(-0.4, x[-1] + 0.4)
        ax.set_xticks(range(0, int(x[-1]) + 1))
        ax.set_xlabel("ε (nats / 1000 km)", fontsize=10.5)
        ax.set_ylabel(name, fontsize=10.5)
        ax.grid(color="#ECEFF1", lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(f"Two cues redrawn together against the sum of each alone ({n} two-cue photos; median, quartile band)",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        P.save(fig, str(HERE / f"fig_stage1.{ext}"), dpi=180)


if __name__ == "__main__":
    main()
