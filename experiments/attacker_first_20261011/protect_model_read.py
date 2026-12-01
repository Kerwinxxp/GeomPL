"""Step 3d: leakage of the protected photo read directly from the attacker model, without the mechanism.

This is how the mPL paper measures mPL in its experiments (learned attacker): the posterior is the model's
output on the release, the prior is the model's output when the secret part carries no information.  Here
  prior      q_E = GeoCLIP belief on the photo with the sensitive regions erased (redrawn with no place)
  posterior  q_I = GeoCLIP belief on the released photo (regions redrawn as at the decoy place L')
  mPL(a, b)  = |log q_I(a)/q_I(b) - log q_E(a)/q_E(b)| / d(a, b)      over pairs of the photo's 215 candidates
The mechanism W_eps is used only to draw the decoy L' ~ W_eps(. | true place); it is not put into the posterior.
Same releases and scores as protect_analyze.py (tau = 1.33); nothing is re-rendered.

Reported against eps, in expectation over the release, median over photos:
  mean and largest mPL over candidate pairs
  violation probability = share of (pair, release) with mPL > eps        (the paper's PBmPL quantity)
  the same three for the unprotected photo (posterior = belief on the original photo)
and, as a signed reading, the evidence the released regions add for the true place against the ring at r km.
Fixed before the results were looked at.

  python protect_model_read.py   -> ANALYSIS_protect_model.md, protect_model_stats.json, fig_protect_model.png
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cue_scale_pilot_20261005"))
import common as C  # noqa: E402

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from cue_table import load_table  # noqa: E402
from segment import RUNS  # noqa: E402

TAU = 1.33
EPS = np.concatenate([[0.05], np.arange(0.25, 50.01, 0.25)])     # linear grid; figures use a linear eps axis
SHOW = [0.05, 0.5, 1, 2, 5, 10, 20, 50]
XMAX = 20                                                        # eps range drawn
R = np.array(C.RADII)
NR = 1 + len(C.RADII) * C.BEARINGS


def mechanism(D_km, eps):
    logits = -eps * D_km / 1000.0 / 2.0
    W = np.exp(logits - logits.max(1, keepdims=True))
    return W / W.sum(1, keepdims=True)


def analyse(z):
    lp = {f: C.logsoftmax(s / TAU) for f, s in zip(z["files"], z["scores"])}
    kind = list(z["kind"])
    D = C.pairwise_km(z["gps"])
    ia, ib = np.triu_indices(len(D), k=1)
    d = D[ia, ib] / 1000.0
    lqE = C.logsoftmax(np.mean([lp["erase_s21.png"], lp["erase_s22.png"]], 0))
    F = np.stack([lp[f] for f in z["release"]]) - lqE              # row c: field of the release drawn for decoy c
    per = np.abs(F[:, ia] - F[:, ib]) / d                          # (release, pair)
    rings = np.array([[k == f"ring{r}" for k in kind[:NR]] for r in R])
    toward = np.array([F[:, 0] - F[:, :NR][:, m].mean(1) for m in rings]).T      # (release, scale)
    Fo = lp["original.png"] - lqE
    orig = np.abs(Fo[ia] - Fo[ib]) / d
    out = dict(mean=[], max=[], viol=[], toward=[], orig_viol=[])
    pm, px = per.mean(1), per.max(1)
    for eps in EPS:
        w = mechanism(D, eps)[0]
        out["mean"].append(float(w @ pm))
        out["max"].append(float(w @ px))
        out["viol"].append(float(w @ (per > eps).mean(1)))
        out["toward"].append((w @ toward).tolist())
        out["orig_viol"].append(float((orig > eps).mean()))
    out.update(orig_mean=float(orig.mean()), orig_max=float(orig.max()),
               orig_toward=[float(Fo[0] - Fo[:NR][m].mean()) for m in rings])
    return out


def main():
    rows = {p["key"]: analyse(np.load(RUNS / "protect_scores" / f"{p['key']}.npz")) for p in load_table()
            if (RUNS / "protect_scores" / f"{p['key']}.npz").exists()}
    aware = json.loads((HERE / "protect_stats.json").read_text(encoding="utf-8"))["photos"]
    G = lambda k: np.array([r[k] for r in rows.values()])  # noqa: E731
    med = lambda M, i: f"{np.median(M[:, i]):.3f} [{np.percentile(M[:, i], 25):.3f}, {np.percentile(M[:, i], 75):.3f}]"  # noqa: E731
    idx = [int(np.argmin(np.abs(EPS - e))) for e in SHOW]
    aware_eps = json.loads((HERE / "protect_stats.json").read_text(encoding="utf-8"))["eps"]
    A = np.array([np.interp(EPS, aware_eps, aware[k]["aware_mean"]) for k in rows])
    L = [f"# Leakage of the protected photo read from the attacker model, no mechanism in the posterior (GeoCLIP, {len(rows)} photos)\n",
         "Definitions in protect_model_read.py.  Prior = belief with the sensitive regions erased; posterior = belief on "
         "the release.  mPL in nats / 1000 km; expectation over the release, median [IQR] over photos.\n",
         "## 1  mPL against epsilon\n",
         "| eps | mean over pairs | largest over pairs | violation probability (mPL > eps) | mean over pairs with the "
         "mechanism in the posterior |", "|---|---|---|---|---|"]
    for i, e in zip(idx, SHOW):
        L.append(f"| {e} | {med(G('mean'), i)} | {np.median(G('max')[:, i]):.0f} | "
                 f"{100 * np.median(G('viol')[:, i]):.0f}% [{100 * np.percentile(G('viol')[:, i], 25):.0f}, "
                 f"{100 * np.percentile(G('viol')[:, i], 75):.0f}] | {np.median(A[:, i]):.3f} |")
    L += [f"\n- unprotected photo (posterior = belief on the original): mean over pairs, median "
          f"{np.median(G('orig_mean')):.3f}; largest, median {np.median(G('orig_max')):.0f}; violation probability at "
          + ", ".join(f"eps {e}: {100 * np.median(G('orig_viol')[:, i]):.0f}%" for i, e in zip(idx, SHOW)),
          "\n## 2  Does the release point at the true place?\n",
          "Evidence the released regions add for the true place against the ring at r km (nats, summed over photos; "
          "positive = toward the true place).  Last row: the same regions in the original photo.\n",
          "| eps | " + " | ".join(f"{r} km" for r in R) + " |", "|---|" + "---|" * len(R)]
    T = G("toward")                                                # (photo, eps, scale)
    for i, e in zip(idx, SHOW):
        L.append(f"| {e} | " + " | ".join(f"{v:.1f}" for v in T[:, i].sum(0)) + " |")
    L.append("| unprotected | " + " | ".join(f"{v:.1f}" for v in G("orig_toward").sum(0)) + " |")
    (HERE / "protect_model_stats.json").write_text(json.dumps(dict(eps=EPS.tolist(), photos=rows)), encoding="utf-8")
    (HERE / "ANALYSIS_protect_model.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    figure(rows, A, T, G)


def figure(rows, A, T, G):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from belief_elicit import plotstyle as S
    S.apply_style(paper=True)
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.4))

    def band(ax, M, col, lab):
        ax.fill_between(EPS, np.percentile(M, 25, 0), np.percentile(M, 75, 0), color=col, alpha=0.15, lw=0)
        ax.plot(EPS, np.median(M, 0), color=col, lw=2.2, label=lab)

    ax = axs[0]
    ax.plot(EPS, EPS, color="#9E9E9E", lw=1.4, ls="--", label="mPL = ε")
    band(ax, G("mean"), S.RED, "protected photo")
    ax.axhline(np.median(G("orig_mean")), color="#455A64", lw=1.6, ls=":", label="unprotected photo")
    ax.set_ylim(0, 8)
    ax.set_ylabel("mPL, mean over place pairs (nats / 1000 km)")
    ax.set_title("a  mPL read from the model", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    ax = axs[1]
    band(ax, 100 * G("viol"), S.RED, "protected photo")
    band(ax, 100 * G("orig_viol"), "#78909C", "unprotected photo")
    ax.set_ylim(0, 100)
    ax.set_ylabel("place pairs with mPL > ε (%)")
    ax.set_title("b  Violation probability", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    ax = axs[2]
    base = G("orig_toward").sum(0)
    for r, col in ((1, "#90CAF9"), (10, "#42A5F5"), (100, "#1E88E5"), (3000, "#0D47A1")):
        j = int(np.flatnonzero(R == r)[0])
        ax.plot(EPS, 100 * T[:, :, j].sum(0) / base[j], color=col, lw=2.2, label=f"against places {r} km away")
    ax.axhline(100, color="#455A64", lw=1.6, ls=":")
    ax.text(XMAX, 97, "unprotected photo = 100%", fontsize=8.5, color="#455A64", ha="right", va="top")
    ax.set_ylim(0, 105)
    ax.set_ylabel("evidence for the true place that the\nredrawn regions still give (% of unprotected)")
    ax.set_title("c  How much the release still points at the true place", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="center right")
    for ax in axs:
        ax.set_xlim(0, XMAX)
        ax.set_xlabel("ε (nats / 1000 km)")
        ax.grid(color="#ECEFF1", lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(f"Protected photos read directly by GeoCLIP, no mechanism in the posterior ({len(rows)} photos; "
                 "a, b: median and IQR over photos)", fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout()
    S.save(fig, str(HERE / "fig_protect_model.png"), dpi=200)


if __name__ == "__main__":
    main()
