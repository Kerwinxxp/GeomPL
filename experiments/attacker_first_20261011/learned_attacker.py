"""Step 3e: an attacker that learns from released photos, instead of taking them at face value.

Why.  protect_model_read.py reads GeoCLIP on the release as it is.  GeoCLIP has never seen a release, so it
believes whatever the redrawn regions show, and the mPL it gives does not move with eps.  In the mPL paper the
attacker is trained on perturbed data, so it knows how far a release can be trusted at each eps.  This script
gives GeoCLIP that training in its smallest form.  The mechanism W_eps is not put into the posterior: it only
produces the training releases, as in the paper.

Attacker.  For a release I_c (sensitive regions redrawn as at the decoy place c) GeoCLIP gives the field
    F_c(a) = log q_{I_c}(a) - log q_E(a)        (what the redrawn regions say, on top of the prior q_E)
The learned attacker keeps GeoCLIP frozen and learns one number, how much to trust that field:
    posterior_beta(a | I_c)  proportional to  q_E(a) * exp(beta * F_c(a))
beta = 1 is the face-value reading of protect_model_read.py, beta = 0 ignores the redrawn regions.
Training, separately for each eps: releases of the training photos drawn by the mechanism, c ~ W_eps(. | true
place), with the true place known; beta maximises the mean log posterior of the true place (concave in beta;
searched on BETA).  Evaluation on photos not used for training (FOLDS-fold over photos, folds by SHA-256 of key).

Reported against eps, on held-out photos, in expectation over the release:
  beta(eps)                               fit on all photos, 95% bootstrap interval over photos
  mPL(a, b) = |beta| |F_c(a) - F_c(b)| / d(a, b), d in 1000 km: mean over candidate pairs, violation
              probability (share of pairs and releases with mPL > eps); the face-value reading beside it
  log posterior of the true place: learned against face value (beta = 1) and against the prior (beta = 0)
Prior, candidates, tau, releases and scores are those of protect_model_read.py; nothing is re-rendered.
Fixed before the results were looked at.

Variant "anchors" (fixed before it was run; the reason is known from check_residual.py).  The decoy set of step 3
is built around the true place (a quarter of it lies within 300 km), so a decoy drawn with no regard to the
true place still tends to look like its region, and a trained attacker picks that up.  In the variant the decoy
is drawn from the 149 fixed anchors only, W_eps(c | a) proportional to exp(-eps d(a, c) / 2) over the anchors,
a set that does not depend on the photo.  Hypotheses, prior, releases and mPL are unchanged.

Option "mprior" (2026-10-13, decided by the user after the runs above; fixed before it was run).  With the prior
q_E (regions redrawn with no place, IP-Adapter off) beta stays at 0.4-0.45 as eps -> 0 in both variants: a release
drawn with no regard to the true place still differs from the prior.  The prior is therefore taken from the same
renderer as the releases, by marginalisation as in step 2:
    q_0 = mean over the 149 fixed anchors c of q_{I_c}       (log-mean-exp of the beliefs on the anchors' releases)
i.e. the belief on a release whose decoy does not depend on the photo.  F_c = log q_{I_c} - log q_0; everything
else unchanged.  The unprotected reference is the original photo against the same q_0.

  python learned_attacker.py [anchors] [mprior]   -> ANALYSIS_learned<tag>.md, learned_stats<tag>.json,
                                                     fig_learned<tag>.png, tag = [_anchors][_mprior]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cue_scale_pilot_20261005"))
import common as C  # noqa: E402

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from cue_table import load_table  # noqa: E402
from protect_model_read import EPS, SHOW, TAU, XMAX, mechanism  # noqa: E402
from segment import RUNS  # noqa: E402

BETA = np.round(np.arange(-1.0, 5.0001, 0.01), 2)
FOLDS, B = 5, 2000
K0, K1 = int(np.argmin(np.abs(BETA))), int(np.argmin(np.abs(BETA - 1)))


def fields(z, anchors=False, mprior=False):
    lp = {f: C.logsoftmax(s / TAU) for f, s in zip(z["files"], z["scores"])}
    D = C.pairwise_km(z["gps"])
    lqE = C.logsoftmax(np.mean([lp["erase_s21.png"], lp["erase_s22.png"]], 0))
    rel = np.stack([lp[f] for f in z["release"]])
    anc = np.flatnonzero(z["kind"] == "anchor")
    if mprior:
        m = rel[anc].max(0)
        lqE = m + np.log(np.exp(rel[anc] - m).mean(0))            # q_0: marginal over photo-independent decoys
    F = rel - lqE                                                  # row c: field of the release drawn for decoy c
    cols = anc if anchors else np.arange(len(D))
    return D, lqE, F[cols], lp["original.png"] - lqE, D[:, cols]


def train_table(lqE, F, Dm):
    """M[e, k] = E_{c ~ W_eps(.|true)} log posterior_beta_k(true place | I_c)."""
    G = np.stack([lqE[0] + b * F[:, 0] - logsumexp(lqE + b * F, axis=1) for b in BETA])     # (beta, release)
    W = np.stack([mechanism(Dm, e)[0] for e in EPS])                                        # (eps, release)
    return W @ G.T, W


def fit(M, idx):
    return M[idx].sum(0).argmax(1)                                 # index into BETA, per eps


def main(anchors=False, mprior=False):
    tag = ("_anchors" if anchors else "") + ("_mprior" if mprior else "")
    note = ((", decoys from the fixed anchors" if anchors else "") + (", prior = marginal over releases" if mprior else ""))
    keys = [p["key"] for p in load_table() if (RUNS / "protect_scores" / f"{p['key']}.npz").exists()]
    data = {k: fields(np.load(RUNS / "protect_scores" / f"{k}.npz"), anchors, mprior) for k in keys}
    M, Wr = zip(*(train_table(data[k][1], data[k][2], data[k][4]) for k in keys))
    M = np.array(M)                                                # (photo, eps, beta)
    n = len(keys)
    order = C.sha_order(keys, "learned_attacker")
    fold = np.array([order.index(k) % FOLDS for k in keys])
    k_all = fit(M, np.arange(n))
    rng = np.random.default_rng(0)
    boot = np.array([BETA[fit(M, rng.integers(0, n, n))] for _ in range(B)])
    lo, hi = np.percentile(boot, [2.5, 97.5], 0)
    k_out = {f: fit(M, np.flatnonzero(fold != f)) for f in range(FOLDS)}

    rows = {}
    for i, k in enumerate(keys):
        D, lqE, F, Fo, _ = data[k]
        ia, ib = np.triu_indices(len(D), k=1)
        d = D[ia, ib] / 1000.0
        per = np.abs(F[:, ia] - F[:, ib]) / d                      # face-value mPL, (release, pair)
        kb = k_out[fold[i]]
        b = np.abs(BETA[kb])
        face_mean = Wr[i] @ per.mean(1)
        viol, face_viol = [], []
        for e, eps in enumerate(EPS):
            w = Wr[i][e]
            on = w > 1e-9
            face_viol.append(float(w[on] @ (per[on] > eps).mean(1)))
            viol.append(float(w[on] @ (b[e] * per[on] > eps).mean(1)))
        e_ix = np.arange(len(EPS))
        orig = np.abs(Fo[ia] - Fo[ib]) / d
        rows[k] = dict(beta=BETA[kb].tolist(), mean=(b * face_mean).tolist(), viol=viol, face_mean=face_mean.tolist(),
                       face_viol=face_viol, ll=M[i, e_ix, kb].tolist(), ll_face=M[i, :, K1].tolist(),
                       ll_prior=M[i, :, K0].tolist(), orig_mean=float(orig.mean()),
                       orig_viol=[float((orig > eps).mean()) for eps in EPS])

    G = lambda q: np.array([r[q] for r in rows.values()])  # noqa: E731
    idx = [int(np.argmin(np.abs(EPS - e))) for e in SHOW]
    iqr = lambda X, i, s=1: f"{s * np.median(X[:, i]):.2f} [{s * np.percentile(X[:, i], 25):.2f}, {s * np.percentile(X[:, i], 75):.2f}]"  # noqa: E731
    L = [f"# An attacker that learns from released photos (GeoCLIP + learned trust, {n} photos{note})\n",
         "Definitions in learned_attacker.py.  beta: how much the trained attacker trusts what the redrawn regions "
         f"show (1 = face value, 0 = ignore).  mPL in nats / 1000 km, on held-out photos ({FOLDS}-fold), expectation "
         "over the release, median [IQR] over photos.\n",
         "| eps | beta, all photos [95% CI] | mPL learned, mean over pairs | mPL face value | violation prob. learned | "
         "violation prob. face value | log posterior of true place: learned - face value | learned - prior |",
         "|---|---|---|---|---|---|---|---|"]
    for i, e in zip(idx, SHOW):
        L.append(f"| {e} | {BETA[k_all[i]]:.2f} [{lo[i]:.2f}, {hi[i]:.2f}] | {iqr(G('mean'), i)} | "
                 f"{np.median(G('face_mean')[:, i]):.2f} | {100 * np.median(G('viol')[:, i]):.0f}% | "
                 f"{100 * np.median(G('face_viol')[:, i]):.0f}% | {np.mean(G('ll')[:, i] - G('ll_face')[:, i]):+.2f} | "
                 f"{np.mean(G('ll')[:, i] - G('ll_prior')[:, i]):+.2f} |")
    mono = np.diff(BETA[k_all])
    L += [f"\n- beta rises with eps on {100 * np.mean(mono >= 0):.0f}% of the grid steps; "
          f"beta at eps {EPS[0]}: {BETA[k_all[0]]:.2f}, at eps {EPS[-1]:.0f}: {BETA[k_all[-1]]:.2f}",
          f"- learned mPL (median over photos) rises from {np.median(G('mean')[:, 0]):.2f} at eps {EPS[0]} to "
          f"{np.median(G('mean')[:, -1]):.2f} at eps {EPS[-1]:.0f}; unprotected photo: {np.median(G('orig_mean')):.2f}",
          f"- photos whose learned mPL (mean over pairs) is at most eps: "
          + ", ".join(f"eps {e}: {int((G('mean')[:, i] <= EPS[i]).sum())}/{n}" for i, e in zip(idx, SHOW))]
    (HERE / f"learned_stats{tag}.json").write_text(json.dumps(dict(
        eps=EPS.tolist(), beta_all=BETA[k_all].tolist(), beta_lo=lo.tolist(), beta_hi=hi.tolist(), photos=rows)), encoding="utf-8")
    (HERE / f"ANALYSIS_learned{tag}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    figure(n, BETA[k_all], lo, hi, G, tag, note)


def figure(n, beta, lo, hi, G, tag, note):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from belief_elicit import plotstyle as S
    S.apply_style(paper=True)
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.4))

    def band(ax, X, col, lab, ls="-"):
        ax.fill_between(EPS, np.percentile(X, 25, 0), np.percentile(X, 75, 0), color=col, alpha=0.15, lw=0)
        ax.plot(EPS, np.median(X, 0), color=col, lw=2.2, ls=ls, label=lab)

    ax = axs[0]
    ax.fill_between(EPS, lo, hi, color=S.BLUE, alpha=0.15, lw=0)
    ax.plot(EPS, beta, color=S.BLUE, lw=2.2, label="learned from releases")
    ax.axhline(1, color=S.RED, lw=1.6, ls="--", label="face value (untrained GeoCLIP)")
    ax.axhline(0, color="#9E9E9E", lw=1.0)
    ax.set_ylabel("trust in the redrawn regions, β")
    ax.set_title("a  What the attacker learns", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")

    ax = axs[1]
    ax.plot(EPS, EPS, color="#9E9E9E", lw=1.4, ls="--", label="mPL = ε")
    band(ax, G("face_mean"), S.RED, "face value")
    band(ax, G("mean"), S.BLUE, "learned from releases")
    ax.axhline(np.median(G("orig_mean")), color="#455A64", lw=1.6, ls=":", label="unprotected photo")
    ax.set_ylim(0, 8)
    ax.set_ylabel("mPL, mean over place pairs (nats / 1000 km)")
    ax.set_title("b  mPL of the protected photo", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    ax = axs[2]
    band(ax, 100 * G("face_viol"), S.RED, "face value")
    band(ax, 100 * G("viol"), S.BLUE, "learned from releases")
    ax.set_ylim(0, 100)
    ax.set_ylabel("place pairs with mPL > ε (%)")
    ax.set_title("c  Violation probability", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    for ax in axs:
        ax.set_xlim(0, XMAX)
        ax.set_xlabel("ε (nats / 1000 km)")
        ax.grid(color="#ECEFF1", lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(f"GeoCLIP trained on released photos: how far it trusts the redrawn regions ({n} photos, held-out"
                 + note + ")", fontsize=11.5, x=0.01, ha="left")
    fig.text(0.01, 0.905, "a: 95% bootstrap band; b, c: median and IQR over photos", fontsize=9, color="#616161")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    S.save(fig, str(HERE / f"fig_learned{tag}.png"), dpi=200)


def replot(anchors, mprior):
    """Redraw the figure from the stored statistics."""
    tag = ("_anchors" if anchors else "") + ("_mprior" if mprior else "")
    note = ((", decoys from the fixed anchors" if anchors else "") + (", prior = marginal over releases" if mprior else ""))
    s = json.loads((HERE / f"learned_stats{tag}.json").read_text(encoding="utf-8"))
    figure(len(s["photos"]), np.array(s["beta_all"]), np.array(s["beta_lo"]), np.array(s["beta_hi"]),
           lambda q: np.array([r[q] for r in s["photos"].values()]), tag, note)


if __name__ == "__main__":
    (replot if "plot" in sys.argv[1:] else main)("anchors" in sys.argv[1:], "mprior" in sys.argv[1:])
