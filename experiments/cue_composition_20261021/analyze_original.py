"""Cue composition of the ORIGINAL photo: do the two true cues of a photo add, or reinforce each other?

Asked by the user on 2026-10-22 after stage 1 (which composes the mechanism's decoys, not the true cues).  No new
rendering: the step-2 coalition renders and scores of attacker_first_20261011 (every subset of the photo's players
removed by location-free inpainting, 4 seeds, scored by the same frozen GeoCLIP over the same 215 candidates).
Same 65 two-cue photos as stage 1.  Fixed before any number was computed:

  belief   v(S) = log q(. | only the players in S kept), q = softmax(score / 1.33), marginalised over the 4
           inpainting seeds by log-mean-exp (as shapley_groups.py).  v(all) is the original photo.
  cues     i, j = the photo's two sensitive players (cue table).  Primary context: every other player kept, as in the
           real photo.  Secondary context: every other player removed.
           E_ij = v(both present) - v(neither)        the evidence the two cues carry together
           E_i  = v(i present, j absent) - v(neither)  the evidence of cue i without cue j;  E_j likewise
           S    = E_i + E_j;   interaction I = E_ij - S
  If the attacker read the two cues as conditionally independent evidence given the place, E_ij = S exactly
  (log-likelihoods add).  Reinforcement (one cue read more sharply in the presence of the other) gives E_ij > S.
  Shapley split (added 2026-10-24 at the user's request; a supplement, it cannot test additivity since the Shapley
  values add by the efficiency axiom): phi_i = (E_i + E_ij - E_j) / 2 = E_i + I / 2, phi_j likewise, phi_i + phi_j = E_ij;
  reported as L(phi_i), L(phi_j) next to L(E_i), L(E_j).
  Readings, as analyze.py: OLS slope and R^2 of E_ij on S over the candidates, rms(I) / rms(S); the pair measure
  L (mean over candidate pairs of |E(a) - E(b)| / d, nats / 1000 km) of E_ij, of S and of E_i + E_j separately;
  by scale: signed evidence E(true) - mean E(ring r).  Over photos: median [quartiles]; mean slope and mean
  L_ij / L_S with 95% bootstrap intervals (2000 resamples, seed 0); photos with slope > 1.
  Hypotheses stated before the run: additive (slope 1) if GeoCLIP reads the cues independently; the user's
  expectation is reinforcement (slope > 1).  Stage 1 found the decoys sub-additive (slope ~0.8).

  <uv python 3.12> analyze_original.py   -> ANALYSIS_original.md, original_stats.json, fig_original.png / .pdf
"""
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

from cue_table import TABLE  # noqa: E402
from segment import RUNS as RUNS_A  # noqa: E402

TAU = 1.33
R = np.array(C.RADII)
NR = 1 + len(C.RADII) * C.BEARINGS
RESAMPLES, SEED = 2000, 0


def beliefs(key):
    """-> {coalition bits or 'original': log belief over candidates (seeds marginalised)}, kind, gps."""
    z = np.load(RUNS_A / "scores" / f"{key}.npz")
    lp = {}
    groups = {}
    for f, s in zip(z["files"], z["scores"]):
        f = str(f)
        if f == "original.png":
            lp["original"] = C.logsoftmax(s / TAU)
        else:
            groups.setdefault(f.split("__")[0][1:], []).append(C.logsoftmax(s / TAU))
    for bits, rows in groups.items():
        A = np.array(rows)
        lp[bits] = np.log(np.exp(A - A.max(0)).mean(0)) + A.max(0)        # log-mean-exp over seeds
    return lp, list(z["kind"]), z["gps"]


def read(F, d, ia, ib, rings):
    gap = np.abs(F[ia] - F[ib])
    return float((gap / d).mean()), [float(F[0] - F[:NR][m].mean()) for m in rings]


def analyse(key):
    m = np.load(TABLE / "masks" / f"{key}.npz")
    sel = np.flatnonzero(m["selected"])
    assert len(sel) == 2, key
    i, j = int(sel[0]), int(sel[1])
    n = len(m["selected"])
    lp, kind, gps = beliefs(key)
    D = C.pairwise_km(gps)
    ia, ib = np.triu_indices(len(D), k=1)
    d = D[ia, ib] / 1000.0
    rings = np.array([[k == f"ring{r}" for k in kind[:NR]] for r in R])

    def bits(keep):
        return "".join("1" if p in keep else "0" for p in range(n))
    out = dict(key=key, cues=[str(m["names"][i]), str(m["names"][j])] if "names" in m.files else [i, j])
    for ctx, others in (("kept", set(range(n)) - {i, j}), ("removed", set())):
        both = lp["original"] if ctx == "kept" else lp[bits(others | {i, j})]
        none, only_i, only_j = lp[bits(others)], lp[bits(others | {i})], lp[bits(others | {j})]
        Eij, Ei, Ej = both - none, only_i - none, only_j - none
        S = Ei + Ej
        A = np.stack([S, np.ones_like(S)], 1)
        (b, a), *_ = np.linalg.lstsq(A, Eij, rcond=None)
        ss = ((Eij - Eij.mean()) ** 2).sum()
        Lij, Tij = read(Eij, d, ia, ib, rings)
        LS, TS = read(S, d, ia, ib, rings)
        Li, _ = read(Ei, d, ia, ib, rings)
        Lj, _ = read(Ej, d, ia, ib, rings)
        phi_i, phi_j = (Ei + Eij - Ej) / 2, (Ej + Eij - Ei) / 2
        assert np.allclose(phi_i + phi_j, Eij)
        Lpi, _ = read(phi_i, d, ia, ib, rings)
        Lpj, _ = read(phi_j, d, ia, ib, rings)
        out[ctx] = dict(slope=float(b), r2=float(1 - ((Eij - b * S - a) ** 2).sum() / ss) if ss > 0 else np.nan,
                        rel=float(np.sqrt(((Eij - S) ** 2).mean()) / np.sqrt((S ** 2).mean())),
                        L_ij=Lij, L_S=LS, L_i=Li, L_j=Lj, L_phi_i=Lpi, L_phi_j=Lpj, E_ij=Tij, E_S=TS)
    return out


def main():
    from render_single import photos
    rows = [analyse(p["key"]) for p in photos()]
    n = len(rows)
    idx = np.random.default_rng(SEED).integers(0, n, (RESAMPLES, n))
    L = [f"# Composition of the two TRUE cues of the original photo: {n} two-cue photos\n",
         "Step-2 coalition renders (location-free inpainting of the removed players, 4 seeds marginalised), the same "
         "frozen GeoCLIP and candidates.  E_ij = evidence of both cues together, S = E_i + E_j = the two cues' evidence "
         "each without the other.  Definitions in analyze_original.py.  Median [quartiles] over photos unless stated.\n"]
    fig_data = {}
    for ctx, title in (("kept", "Primary: the other players kept (as in the real photo)"),
                       ("removed", "Secondary: the other players removed")):
        G = lambda k: np.array([r[ctx][k] for r in rows], float)  # noqa: E731
        sl, r2, rel = G("slope"), G("r2"), G("rel")
        Lij, LS, Li, Lj = G("L_ij"), G("L_S"), G("L_i"), G("L_j")
        q = lambda X, p: float(np.nanpercentile(X, p))  # noqa: E731
        ci = lambda X: (float(np.nanmean(X)), float(np.nanpercentile(np.nanmean(X[idx], 1), 2.5)),  # noqa: E731
                        float(np.nanpercentile(np.nanmean(X[idx], 1), 97.5)))
        ms, rat = ci(sl), ci(Lij / LS)
        L += [f"## {title}\n",
              "| reading | median [quartiles] | mean [95% bootstrap] |", "|---|---|---|",
              f"| slope of E_ij on S | {np.median(sl):.2f} [{q(sl, 25):.2f}, {q(sl, 75):.2f}] | {ms[0]:.2f} [{ms[1]:.2f}, {ms[2]:.2f}] |",
              f"| R^2 | {np.median(r2):.2f} [{q(r2, 25):.2f}, {q(r2, 75):.2f}] | |",
              f"| rms(I) / rms(S) | {np.median(rel):.2f} [{q(rel, 25):.2f}, {q(rel, 75):.2f}] | |",
              f"| L_ij (both together) | {np.median(Lij):.2f} [{q(Lij, 25):.2f}, {q(Lij, 75):.2f}] | |",
              f"| L_S = L(E_i + E_j) | {np.median(LS):.2f} [{q(LS, 25):.2f}, {q(LS, 75):.2f}] | |",
              f"| L_i + L_j | {np.median(Li + Lj):.2f} [{q(Li + Lj, 25):.2f}, {q(Li + Lj, 75):.2f}] | |",
              f"| L_ij / L_S | {np.median(Lij / LS):.2f} [{q(Lij / LS, 25):.2f}, {q(Lij / LS, 75):.2f}] | {rat[0]:.2f} [{rat[1]:.2f}, {rat[2]:.2f}] |",
              f"| L_ij / (L_i + L_j) | {np.median(Lij / (Li + Lj)):.2f} [{q(Lij / (Li + Lj), 25):.2f}, {q(Lij / (Li + Lj), 75):.2f}] | |",
              f"| Shapley: L(phi_i), cue i | {np.median(G('L_phi_i')):.2f} [{q(G('L_phi_i'), 25):.2f}, {q(G('L_phi_i'), 75):.2f}] | (alone: {np.median(Li):.2f}) |",
              f"| Shapley: L(phi_j), cue j | {np.median(G('L_phi_j')):.2f} [{q(G('L_phi_j'), 25):.2f}, {q(G('L_phi_j'), 75):.2f}] | (alone: {np.median(Lj):.2f}) |",
              f"| Shapley: L(phi_i) + L(phi_j) | {np.median(G('L_phi_i') + G('L_phi_j')):.2f} | (both together L_ij: {np.median(Lij):.2f}) |",
              "", f"- photos with slope > 1: {int(np.sum(sl > 1))} / {n}; with L_ij > L_S: {int(np.sum(Lij > LS))} / {n}",
              "", "By scale, median over photos (nats): signed evidence E(true) - mean E(ring r)\n",
              "| field | " + " | ".join(f"{r:g} km" for r in R) + " |", "|---|" + "---|" * len(R)]
        Eij, ES = np.array([r[ctx]["E_ij"] for r in rows]), np.array([r[ctx]["E_S"] for r in rows])
        for name, X in (("E_ij (both)", Eij), ("S = E_i + E_j", ES), ("interaction", Eij - ES)):
            L.append(f"| {name} | " + " | ".join(f"{v:+.2f}" for v in np.median(X, 0)) + " |")
        L.append("")
        fig_data[ctx] = (sl, Lij, LS, Li + Lj)
    st = json.loads((HERE / "stage1_stats.json").read_text(encoding="utf-8"))
    st_sl = np.array([r["slope"] for r in st]).mean(1)
    L += [f"For comparison, stage 1 (the two DECOYS of the mechanism, same photos): slope median {np.median(st_sl):.2f}.",
          "", "Hypotheses before the run: slope 1 if the attacker reads the cues as conditionally independent evidence; "
          "the user's expectation was reinforcement (slope > 1)."]
    (HERE / "ANALYSIS_original.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (HERE / "original_stats.json").write_text(json.dumps(rows), encoding="utf-8")
    print("\n".join(L))
    figure(fig_data, st_sl, n)


def figure(fd, st_sl, n):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(C.ROOT))
    from belief_elicit import plotstyle as P
    P.apply_style(paper=True)
    sl, Lij, LS, Lsum = fd["kept"]
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axs[0]
    ax.hist(st_sl, bins=np.arange(0, 2.05, 0.1), color=P.ORANGE, alpha=0.55, label="mechanism's two decoys (stage 1)")
    ax.hist(sl, bins=np.arange(0, 2.05, 0.1), color=P.BLUE, alpha=0.55, label="two true cues (original photo)")
    ax.axvline(1, color=P.INK, lw=1.2, ls="--")
    ax.annotate("additive", (1, ax.get_ylim()[1]), xytext=(3, -12), textcoords="offset points", fontsize=9, color=P.INK)
    ax.set_xlabel("slope of the joint field on the sum of the single-cue fields", fontsize=10)
    ax.set_ylabel("photos", fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax = axs[1]
    names = ["cue i alone", "cue j alone", "sum  L_i + L_j", "if fields added  L(E_i + E_j)", "both together  L_ij",
             "Shapley φ_i", "Shapley φ_j"]
    data = [None, None, Lsum, LS, Lij, None, None]
    rows = json.loads((HERE / "original_stats.json").read_text(encoding="utf-8"))
    data[0] = np.array([r["kept"]["L_i"] for r in rows])
    data[1] = np.array([r["kept"]["L_j"] for r in rows])
    data[5] = np.array([r["kept"]["L_phi_i"] for r in rows])
    data[6] = np.array([r["kept"]["L_phi_j"] for r in rows])
    cols = [P.BLUE, P.BLUE, P.INK, P.ORANGE, P.RED, P.PURPLE, P.PURPLE]
    for k, (nm, X, c) in enumerate(zip(names, data, cols)):
        ax.bar(k, np.median(X), color=c, alpha=0.8, width=0.6)
        ax.errorbar(k, np.median(X), yerr=[[np.median(X) - np.percentile(X, 25)], [np.percentile(X, 75) - np.median(X)]],
                    color=P.INK, capsize=3, lw=1)
        ax.text(k, np.percentile(X, 75) + 0.1, f"{np.median(X):.2f}", ha="center", fontsize=9, color=c)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=8.5, rotation=15, ha="right")
    ax.set_ylabel("evidence of the true cues, L (nats / 1000 km)", fontsize=10)
    ax.set_title("original photo, other players kept (median, quartiles)", fontsize=10, loc="left")
    for a in axs:
        a.grid(color="#ECEFF1", lw=0.6)
        a.set_axisbelow(True)
    fig.suptitle(f"Do the two true cues of a photo add? ({n} two-cue photos)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        P.save(fig, str(HERE / f"fig_original.{ext}"), dpi=180)


if __name__ == "__main__":
    main()
