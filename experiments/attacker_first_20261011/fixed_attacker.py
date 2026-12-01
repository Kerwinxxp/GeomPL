"""Step 3f: ONE attacker, trained once on releases and then frozen, used at every eps.

Requirement (user, 2026-10-13): the attack model must be the same at every eps.  learned_attacker.py refits its
trust beta for each eps, i.e. it is a different model at each eps; with one beta for all eps its mPL is a constant
times the face-value mPL, which does not move with eps.  A frozen model does not see eps.  It can react to the
noise only through the release itself, so its trust is made a function of what it sees there:

    posterior(a | I)  proportional to  q_0(a) * exp(beta(I) * F(a)),     F = log q_I - log q_0
    beta(I) = w0 + w1 z1 + w2 z2 + w3 z3
with three features of the release, computed from GeoCLIP's own outputs only (no eps, no decoy, no true place).
Let q_R = softmax(F) be what the redrawn regions say on their own and q_0 what the rest of the photo says:
    s1  overlap of the two messages             sum_a sqrt(q_R(a) q_0(a))
    s2  how far apart they point                log10(1 + sum_ab q_R(a) q_0(b) d(a, b) [km])
    s3  how specific the regions' message is    entropy of q_R / log(number of candidates)
z = features standardised on the training photos.  q_0 is the marginal prior of learned_attacker.py (mprior).

Training, once: releases of the training photos pooled over eps uniform on the grid up to EPS_TRAIN, decoy
c ~ W_eps(. | true place), true place known; w maximises the mean log posterior of the true place (concave in w).
The frozen model is then evaluated at every eps on photos it was not trained on (FOLDS-fold over photos).

Reported against eps, held-out, expectation over the release:
  mean trust of the frozen model E[beta(I)]; mPL = |beta(I)| |F(a) - F(b)| / d(a, b), mean over pairs; violation
  probability; and the same for the frozen model without features (beta = w0, one number for all eps) and for
  the face-value reading (beta = 1).  Weights w with a 95% bootstrap interval over photos.
Fixed before the results were looked at.

  python fixed_attacker.py [anchors]   -> ANALYSIS_fixed[_anchors].md, fixed_stats[_anchors].json, fig_fixed[_anchors].png
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cue_scale_pilot_20261005"))
import common as C  # noqa: E402

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from cue_table import load_table  # noqa: E402
from learned_attacker import fields  # noqa: E402
from protect_model_read import EPS, SHOW, XMAX, mechanism  # noqa: E402
from segment import RUNS  # noqa: E402

EPS_TRAIN, FOLDS, B = 20.0, 5, 300
NAMES = ["constant", "overlap of the two messages", "distance between them", "specificity of the regions' message"]


def features(D, lq0, F):
    qR, q0 = softmax(F, axis=1), np.exp(lq0)
    return np.stack([np.sqrt(qR * q0).sum(1), np.log10(1 + (qR @ D) @ q0), -(qR * np.log(qR + 1e-300)).sum(1) / np.log(len(q0))], 1)


class Model:
    """Weights w and the standardisation of the features; the same object is applied at every eps."""

    def __init__(self, S, lq0, F, om, use):
        """S, lq0, F, om: one entry per training photo (the photos' candidate sets differ in size)."""
        self.use = use
        flat, w = np.concatenate(S), np.concatenate(om)
        self.mu = (w[:, None] * flat).sum(0) / w.sum()
        self.sd = np.sqrt((w[:, None] * (flat - self.mu) ** 2).sum(0) / w.sum())
        X = [self.design(s) for s in S]

        def neg(wv):
            val, grad = 0.0, 0.0
            for x, l, f, o in zip(X, lq0, F, om):
                beta = x @ wv                                              # one trust per release
                Z = l + beta[:, None] * f
                lse = logsumexp(Z, axis=1)
                g = f[:, 0] - (np.exp(Z - lse[:, None]) * f).sum(1)        # d log posterior(true) / d beta
                val += o @ (l[0] + beta * f[:, 0] - lse)
                grad = grad + (o * g) @ x
            return -val / w.sum(), -grad / w.sum()

        self.w = minimize(neg, np.r_[0.5, np.zeros(X[0].shape[-1] - 1)], jac=True, method="BFGS").x

    def design(self, S):
        z = (S - self.mu) / self.sd
        return np.concatenate([np.ones(S.shape[:-1] + (1,)), z[..., self.use]], -1)

    def beta(self, S):
        return self.design(S) @ self.w


def main(anchors=False):
    tag = "_anchors" if anchors else ""
    keys = [p["key"] for p in load_table() if (RUNS / "protect_scores" / f"{p['key']}.npz").exists()]
    data = [fields(np.load(RUNS / "protect_scores" / f"{k}.npz"), anchors, True) for k in keys]
    D = [d[0] for d in data]
    lq0 = [d[1] for d in data]                                            # per photo: (candidate,)
    F = [d[2] for d in data]                                              # (release, candidate)
    S = [features(d[0], d[1], d[2]) for d in data]                        # (release, feature)
    Wr = [np.stack([mechanism(d[4], e)[0] for e in EPS]) for d in data]   # (eps, release)
    om = [w[EPS <= EPS_TRAIN].mean(0) for w in Wr]                        # training weights: eps pooled
    pick = lambda X, ix: [X[j] for j in ix]  # noqa: E731
    mean_trust = lambda m: np.mean([w @ m.beta(s) for w, s in zip(Wr, S)], 0)  # noqa: E731
    n = len(keys)
    order = C.sha_order(keys, "learned_attacker")
    fold = np.array([order.index(k) % FOLDS for k in keys])
    ALL, CONST = [0, 1, 2], []

    full = Model(S, lq0, F, om, ALL)
    rng = np.random.default_rng(0)
    bw, btrust = [], []
    for _ in range(B):
        ix = rng.integers(0, n, n)
        m = Model(pick(S, ix), pick(lq0, ix), pick(F, ix), pick(om, ix), ALL)
        bw.append(m.w)
        btrust.append(mean_trust(m))
    wlo, whi = np.percentile(bw, [2.5, 97.5], 0)
    tlo, thi = np.percentile(btrust, [2.5, 97.5], 0)

    beta, beta_c = [None] * n, [None] * n
    for f in range(FOLDS):
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        m = Model(pick(S, tr), pick(lq0, tr), pick(F, tr), pick(om, tr), ALL)
        mc = Model(pick(S, tr), pick(lq0, tr), pick(F, tr), pick(om, tr), CONST)
        for j in te:
            beta[j], beta_c[j] = m.beta(S[j]), mc.beta(S[j])

    def loglik(b, i):
        return lq0[i][0] + b * F[i][:, 0] - logsumexp(lq0[i] + b[:, None] * F[i], axis=1)

    rows = {}
    for i, k in enumerate(keys):
        Di = D[i]
        ia, ib = np.triu_indices(len(Di), k=1)
        d = Di[ia, ib] / 1000.0
        per = np.abs(F[i][:, ia] - F[i][:, ib]) / d                       # face-value mPL, (release, pair)
        pm = per.mean(1)
        b, bc = np.abs(beta[i]), np.abs(beta_c[i])
        viol, viol_c, viol_f = [], [], []
        for e, eps in enumerate(EPS):
            w = Wr[i][e]
            on = w > 1e-9
            viol.append(float(w[on] @ (b[on, None] * per[on] > eps).mean(1)))
            viol_c.append(float(w[on] @ (bc[on, None] * per[on] > eps).mean(1)))
            viol_f.append(float(w[on] @ (per[on] > eps).mean(1)))
        Fo = data[i][3]
        orig = np.abs(Fo[ia] - Fo[ib]) / d
        rows[k] = dict(trust=(Wr[i] @ beta[i]).tolist(), mean=(Wr[i] @ (b * pm)).tolist(), const=(Wr[i] @ (bc * pm)).tolist(),
                       face=(Wr[i] @ pm).tolist(), viol=viol, viol_const=viol_c, viol_face=viol_f,
                       ll=(Wr[i] @ loglik(beta[i], i)).tolist(), ll_const=(Wr[i] @ loglik(beta_c[i], i)).tolist(),
                       ll_face=(Wr[i] @ loglik(np.ones(len(F[i])), i)).tolist(),
                       ll_prior=(Wr[i] @ loglik(np.zeros(len(F[i])), i)).tolist(), orig_mean=float(orig.mean()))

    G = lambda q: np.array([r[q] for r in rows.values()])  # noqa: E731
    idx = [int(np.argmin(np.abs(EPS - e))) for e in SHOW]
    trust = mean_trust(full)
    note = ", decoys from the fixed anchors" if anchors else ""
    L = [f"# One attacker trained once on releases, frozen, used at every eps ({n} photos{note})\n",
         "Definitions in fixed_attacker.py.  Prior = marginal over releases.  mPL in nats / 1000 km, held-out photos "
         f"({FOLDS}-fold), expectation over the release, median over photos.\n",
         "## The frozen model\n", "trust beta(I) = sum of weight x standardised feature; weights fit on all photos [95% bootstrap CI]\n",
         "| feature of the release | weight |", "|---|---|"]
    L += [f"| {nm} | {w:+.3f} [{a:+.3f}, {b_:+.3f}] |" for nm, w, a, b_ in zip(NAMES, full.w, wlo, whi)]
    L += ["\n## Against eps (the same model at every eps)\n",
          "| eps | mean trust [95% CI] | mPL, frozen model | mPL, frozen model without features | mPL, face value | "
          "violation prob. frozen / without features / face value | log posterior of true place: frozen - without "
          "features | frozen - face value | frozen - prior |", "|---|---|---|---|---|---|---|---|---|"]
    for i, e in zip(idx, SHOW):
        L.append(f"| {e} | {trust[i]:.2f} [{tlo[i]:.2f}, {thi[i]:.2f}] | {np.median(G('mean')[:, i]):.2f} "
                 f"[{np.percentile(G('mean')[:, i], 25):.2f}, {np.percentile(G('mean')[:, i], 75):.2f}] | "
                 f"{np.median(G('const')[:, i]):.2f} | {np.median(G('face')[:, i]):.2f} | "
                 f"{100 * np.median(G('viol')[:, i]):.0f}% / {100 * np.median(G('viol_const')[:, i]):.0f}% / "
                 f"{100 * np.median(G('viol_face')[:, i]):.0f}% | {np.mean(G('ll')[:, i] - G('ll_const')[:, i]):+.3f} | "
                 f"{np.mean(G('ll')[:, i] - G('ll_face')[:, i]):+.2f} | {np.mean(G('ll')[:, i] - G('ll_prior')[:, i]):+.2f} |")
    med = np.median(G("mean"), 0)
    up = EPS <= XMAX
    L += [f"\n- frozen model, median mPL: {med[0]:.2f} at eps {EPS[0]}, {med[idx[SHOW.index(5)]]:.2f} at eps 5, "
          f"{med[idx[SHOW.index(20)]]:.2f} at eps 20; rises on {100 * np.mean(np.diff(med[up]) >= 0):.0f}% of the grid steps up to eps {XMAX}",
          f"- photos whose frozen-model mPL is higher at eps 20 than at eps {EPS[0]}: "
          f"{int((G('mean')[:, idx[SHOW.index(20)]] > G('mean')[:, 0]).sum())} / {n}",
          f"- unprotected photo: {np.median(G('orig_mean')):.2f}",
          "- photos whose frozen-model mPL (mean over pairs) is at most eps: "
          + ", ".join(f"eps {e}: {int((G('mean')[:, i] <= EPS[i]).sum())}/{n}" for i, e in zip(idx, SHOW))]
    (HERE / f"fixed_stats{tag}.json").write_text(json.dumps(dict(
        eps=EPS.tolist(), w=full.w.tolist(), w_lo=wlo.tolist(), w_hi=whi.tolist(), trust=trust.tolist(),
        trust_lo=tlo.tolist(), trust_hi=thi.tolist(), photos=rows)), encoding="utf-8")
    (HERE / f"ANALYSIS_fixed{tag}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    figure(tag)


def figure(tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from belief_elicit import plotstyle as S
    S.apply_style(paper=True)
    st = json.loads((HERE / f"fixed_stats{tag}.json").read_text(encoding="utf-8"))
    eps = np.array(st["eps"])
    G = lambda q: np.array([r[q] for r in st["photos"].values()])  # noqa: E731
    n = len(st["photos"])
    CONST = "#78909C"
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.6))

    def band(ax, X, col, lab):
        ax.fill_between(eps, np.percentile(X, 25, 0), np.percentile(X, 75, 0), color=col, alpha=0.13, lw=0)
        ax.plot(eps, np.median(X, 0), color=col, lw=2.2, label=lab)

    ax = axs[0]
    ax.axhline(1, color=S.RED, lw=1.6, ls="--", label="face value (untrained GeoCLIP)")
    ax.plot(eps, np.mean(G("const") / G("face"), 0), color=CONST, lw=2.2, label="frozen model, one trust for every release")
    ax.fill_between(eps, st["trust_lo"], st["trust_hi"], color=S.BLUE, alpha=0.15, lw=0)
    ax.plot(eps, st["trust"], color=S.BLUE, lw=2.2, label="frozen model, trust read from the release")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("mean trust in the redrawn regions, β")
    ax.set_title("a  How much the one model trusts the releases it gets at each ε", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    ax = axs[1]
    ax.plot(eps, eps, color="#9E9E9E", lw=1.4, ls="--", label="mPL = ε")
    band(ax, G("face"), S.RED, "face value")
    band(ax, G("const"), CONST, "frozen model, one trust for every release")
    band(ax, G("mean"), S.BLUE, "frozen model, trust read from the release")
    ax.set_ylim(0, 5)
    ax.set_ylabel("mPL, mean over place pairs (nats / 1000 km)")
    ax.set_title("b  mPL of the protected photo", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8, loc="upper right")

    ax = axs[2]
    for q, col, lab in (("face", S.RED, "face value"), ("const", CONST, "frozen model, one trust for every release"),
                        ("mean", S.BLUE, "frozen model, trust read from the release")):
        ax.plot(eps, 100 * np.mean(G(q) <= eps, 0), color=col, lw=2.2, label=lab)
    ax.set_ylim(0, 102)
    ax.set_ylabel("photos whose mean mPL is at most ε (%)")
    ax.set_title("c  Photos that meet the budget ε", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    for ax in axs:
        ax.set_xlim(0, XMAX)
        ax.set_xlabel("ε (nats / 1000 km)")
        ax.grid(color="#ECEFF1", lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(f"One attacker, trained once and frozen, used at every ε ({n} photos, held-out"
                 + (", decoys from the fixed anchors" if tag else "") + ")", fontsize=11.5, x=0.01, ha="left")
    fig.text(0.01, 0.905, "a: 95% bootstrap band; b: median and IQR over photos", fontsize=9, color="#616161")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    S.save(fig, str(HERE / f"fig_fixed{tag}.png"), dpi=200)


if __name__ == "__main__":
    if "plot" in sys.argv[1:]:
        figure("_anchors" if "anchors" in sys.argv[1:] else "")
    else:
        main("anchors" in sys.argv[1:])
