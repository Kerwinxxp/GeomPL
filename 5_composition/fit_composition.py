"""A composition law: the leakage of the full release as a function of the single-cue leakages (user, 2026-10-29).

Data: the loc200 run, 150 photos with 2-5 sensitive cues, 9 eps x 4 draws; per observation (photo, eps, draw) the mPL
of the full release L_all and of each single-cue release L_k (cue k at its decoy, the others as in R), the cue's
vocabulary group t(k) (10 groups), and the evidence fields F_all, F_k over the 215 candidates.  No new renders.
Check data: the true cues of the original photo (step-2 coalition values, others kept): E_all, E_k, one observation
per photo (as analyze_stage2.true_cues).

Fixed before any number was computed:
  models (L level)   M0  L_all = sum_k L_k                       no parameter
                     M1  L_all = a * sum_k L_k                   a
                     M2  L_all = b * max_k L_k                   b
                     M3  L_all = c * (sum_k L_k^p)^(1/p)         c, p   (p = 1 sum, p -> inf max)
                     M4  L_all = sum_k alpha_t(k) L_k            one alpha per group
                     M5  L_all = (sum_k alpha_t(k) L_k^p)^(1/p)  alpha per group, p
  models (field)     F1  F_all = a * sum_k F_k                   a         then L = mPL of the predicted field
                     F4  F_all = sum_k alpha_t(k) F_k            alpha per group
  loss               squared error of log L_all (eps spans two orders of magnitude; relative error counts equally);
                     field models by least squares on the fields, pooled over candidates and observations
  validation         5-fold cross-validation by photo (seed 0): held-out R^2 of log L_all and median |relative error|;
                     parameters refit on all data; 95% bootstrap intervals over photos (1000 resamples, seed 0)
  by eps             M3 refit per eps (p against eps)
  groups             alpha reported with the number of cues of the group; groups with < 10 cues flagged
Hypotheses: H1 p > 1 (interval excludes 1) and M3 beats M1 out of sample; H2 group weights add < 0.02 held-out R^2
over the unweighted model of the same form (composition is "who is strongest", not "which group"); H3 the true cues
give a p of the same order.

  <uv python 3.12> fit_composition.py   -> ANALYSIS_fit.md, fit_stats.json, fig_fit.png / .pdf
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
import plot_per_photo as PP  # noqa: E402  (activates streetclip)
import analyze_original as AO  # noqa: E402
import analyze_stage2 as A2  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from cue_table import TABLE  # noqa: E402

A1, RUNS, RUNS_A, TAU = PP.A1, PP.RUNS, PP.RUNS_A, PP.TAU
FOLDS, RESAMPLES, SEED, MIN_GROUP = 5, 1000, 0, 10


# ------------------------------------------------------------------ data
def load_decoys(key):
    """-> list of observations dict(photo, eps, draw, L_all, L=[L_k], t=[group of k], F_all, F=[F_k], geom)."""
    z = np.load(RUNS / "scores" / f"{key}.npz")
    za = np.load(RUNS_A / "protect_a_loc200_scores" / f"{key}.npz")
    lp = {f: A1.C.logsoftmax(s / TAU) for f, s in zip(z["files"], z["scores"])}
    lpa = {f: A1.C.logsoftmax(s / TAU) for f, s in zip(za["files"], za["scores"])}
    meta = json.loads((RUNS / key / "meta.json").read_text(encoding="utf-8"))
    n = len(meta["cues"])
    geom = A2.geometry(z["gps"], list(z["kind"]))
    cells = {}
    for name, m in meta["releases"].items():
        c = cells.setdefault((m["eps"], m["draw"]), [lpa[m["full"]] - lpa["ref.png"], [None] * n])
        c[1][m["cue"]] = lp[name] - lp["ref.png"]
    obs = []
    for (e, r), (Fa, Fk) in sorted(cells.items()):
        assert all(f is not None for f in Fk), key
        obs.append(dict(photo=key, eps=e, draw=r, L_all=A1.read(Fa, *geom)[0], L=[A1.read(f, *geom)[0] for f in Fk],
                        t=list(meta["cues"]), F_all=Fa, F=Fk, geom=geom))
    return obs


def load_true(key):
    m = np.load(TABLE / "masks" / f"{key}.npz")
    sel = [int(x) for x in np.flatnonzero(m["selected"])]
    n_players = len(m["selected"])
    lp, kind, gps = AO.beliefs(key)
    geom = A2.geometry(gps, kind)
    others = set(range(n_players)) - set(sel)
    bits = lambda keep: "".join("1" if p in keep else "0" for p in range(n_players))  # noqa: E731
    none = lp[bits(others)]
    Ea = lp["original"] - none
    Ek = [lp[bits(others | {k})] - none for k in sel]
    meta = json.loads((RUNS / key / "meta.json").read_text(encoding="utf-8"))
    assert len(meta["cues"]) == len(sel), key
    return dict(photo=key, eps=None, draw=None, L_all=A1.read(Ea, *geom)[0], L=[A1.read(e, *geom)[0] for e in Ek],
                t=list(meta["cues"]), F_all=Ea, F=Ek, geom=geom)


# ------------------------------------------------------------------ models at the L level
def design(obs, groups):
    """-> y (log L_all), X = (L [obs x nmax] zero-padded, G [obs x nmax] group index, M [obs x nmax] mask)."""
    y = np.log([o["L_all"] for o in obs])
    nmax = max(len(o["L"]) for o in obs)
    Lm, G, M = np.zeros((len(obs), nmax)), np.zeros((len(obs), nmax), int), np.zeros((len(obs), nmax), bool)
    for i, o in enumerate(obs):
        n = len(o["L"])
        Lm[i, :n], G[i, :n], M[i, :n] = o["L"], [groups.index(t) for t in o["t"]], True
    return y, (Lm, G, M)


def subset(X, sel):
    return tuple(a[sel] for a in X)


def pnorm(L, p, w=None):
    """row-wise (sum_k w_k L_k^p)^(1/p), computed stably for large p (zero-padded entries contribute 0)."""
    m = L.max(1, keepdims=True)
    s = (L / m) ** p
    if w is not None:
        s = w * s
    return m[:, 0] * s.sum(1) ** (1.0 / p)


def predict(model, theta, X, ng):
    L, G, M = X
    if model == "M0":
        return L.sum(1)
    if model == "M1":
        return np.exp(theta[0]) * L.sum(1)
    if model == "M2":
        return np.exp(theta[0]) * L.max(1)
    if model == "M3":
        return np.exp(theta[0]) * pnorm(L, np.exp(theta[1]))
    if model == "M4":
        return (np.exp(theta[G]) * M * L).sum(1)
    if model == "M5":
        return pnorm(L, np.exp(theta[ng]), np.exp(theta[G]) * M)
    raise ValueError(model)


N_PARAM = {"M0": 0, "M1": 1, "M2": 1, "M3": 2, "M4": None, "M5": None}


def fit(model, y, X, ng):
    k = N_PARAM[model]
    if k is None:
        k = ng + (1 if model == "M5" else 0)
    if k == 0:
        return np.zeros(0)
    x0 = np.zeros(k)
    if model == "M3":
        x0[1] = np.log(2.0)
    if model == "M5":
        x0[ng] = np.log(2.0)
    loss = lambda th: float(((np.log(predict(model, th, X, ng)) - y) ** 2).sum())  # noqa: E731
    r = minimize(loss, x0, method="L-BFGS-B")
    r2 = minimize(loss, r.x, method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-9, maxiter=20000))
    return r2.x if r2.fun <= r.fun else r.x


def score(y, pred):
    e = np.log(pred) - y
    return dict(r2=float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()), rel=float(np.median(np.abs(np.expm1(e)))),
                rmse_log=float(np.sqrt((e ** 2).mean())))


# ------------------------------------------------------------------ models at the field level
def field_fit(obs, groups, weighted):
    """least squares F_all ~ sum of group-summed F_k (weighted) or ~ a * sum F_k; -> coefficient vector."""
    rows, ys = [], []
    for o in obs:
        if weighted:
            cols = np.zeros((len(o["F_all"]), len(groups)))
            for f, t in zip(o["F"], o["t"]):
                cols[:, groups.index(t)] += f
        else:
            cols = np.sum(o["F"], 0)[:, None]
        rows.append(cols)
        ys.append(o["F_all"])
    A, b = np.concatenate(rows), np.concatenate(ys)
    coef, *_ = np.linalg.lstsq(A, b, rcond=None)
    return coef


def field_predict(coef, obs, groups, weighted):
    out = np.zeros(len(obs))
    for i, o in enumerate(obs):
        if weighted:
            F = sum(coef[groups.index(t)] * f for f, t in zip(o["F"], o["t"]))
        else:
            F = coef[0] * np.sum(o["F"], 0)
        out[i] = A1.read(F, *o["geom"])[0]
    return out


# ------------------------------------------------------------------ evaluation
def cross_validate(obs, groups, models, field_models, rng):
    photos = sorted({o["photo"] for o in obs})
    perm = rng.permutation(len(photos))
    fold_of = {photos[j]: i % FOLDS for i, j in enumerate(perm)}
    ng = len(groups)
    y, X = design(obs, groups)
    pred = {m: np.zeros(len(obs)) for m in models + field_models}
    for f in range(FOLDS):
        tr = np.array([fold_of[o["photo"]] != f for o in obs])
        te = ~tr
        Xtr, Xte = subset(X, tr), subset(X, te)
        for m in models:
            th = fit(m, y[tr], Xtr, ng)
            pred[m][te] = predict(m, th, Xte, ng)
        otr, ote = [o for o, k in zip(obs, tr) if k], [o for o, k in zip(obs, te) if k]
        for m in field_models:
            coef = field_fit(otr, groups, weighted=(m == "F4"))
            pred[m][te] = field_predict(coef, ote, groups, weighted=(m == "F4"))
    return {m: score(y, p) for m, p in pred.items()}, pred, y


def bootstrap(obs, groups, model, rng, by_photo=True):
    """parameter vectors of `model` refit on photo resamples."""
    photos = sorted({o["photo"] for o in obs})
    idx = {p: [i for i, o in enumerate(obs) if o["photo"] == p] for p in photos}
    ng = len(groups)
    y, X = design(obs, groups)
    out = []
    for _ in range(RESAMPLES):
        pick = rng.integers(0, len(photos), len(photos))
        sel = np.concatenate([idx[photos[j]] for j in pick])
        out.append(fit(model, y[sel], subset(X, sel), ng))
    return np.array(out)


def main():
    from render_single import photos
    keys = [p["key"] for p in photos((2, 3, 4, 5)) if (RUNS / "scores" / f"{p['key']}.npz").exists()]
    obs = [o for k in keys for o in load_decoys(k)]
    true = [load_true(k) for k in keys]
    groups = sorted({t for o in true for t in o["t"]})
    counts = {g: sum(t == g for o in true for t in o["t"]) for g in groups}
    ng = len(groups)
    eps_list = sorted({o["eps"] for o in obs})
    models, field_models = ["M0", "M1", "M2", "M3", "M4", "M5"], ["F1", "F4"]
    rng = np.random.default_rng(SEED)
    L = [f"# A composition law for the leakage: {len(keys)} photos (2-5 cues), {len(obs)} observations (photo x eps x draw)\n",
         "Definitions and hypotheses in fit_composition.py.  Loss: squared error of log L_all.  "
         f"Held-out = {FOLDS}-fold cross-validation by photo.  Cue groups: " + ", ".join(f"{g} ({counts[g]})" for g in groups) + ".\n"]

    # ---- 1 decoys, pooled over eps ------------------------------------------------------------------------
    cv, pred, y = cross_validate(obs, groups, models, field_models, rng)
    full = {m: fit(m, y, design(obs, groups)[1], ng) for m in models}
    boots = {m: bootstrap(obs, groups, m, np.random.default_rng(SEED)) for m in ("M1", "M2", "M3", "M4", "M5")}
    coef_f1, coef_f4 = field_fit(obs, groups, False), field_fit(obs, groups, True)

    def q(a):
        return f"{np.median(a):.2f} [{np.percentile(a, 2.5):.2f}, {np.percentile(a, 97.5):.2f}]"
    L += ["## 1  Mechanism's decoys, all eps pooled: held-out fit of each model\n",
          "| model | form | parameters (fit on all; 95% bootstrap over photos) | held-out R^2 of log L_all | median rel. error |",
          "|---|---|---|---|---|"]
    forms = {"M0": "sum_k L_k", "M1": "a * sum_k L_k", "M2": "b * max_k L_k", "M3": "c * (sum_k L_k^p)^(1/p)",
             "M4": "sum_k alpha_t L_k", "M5": "(sum_k alpha_t L_k^p)^(1/p)", "F1": "field: a * sum_k F_k",
             "F4": "field: sum_k alpha_t F_k"}
    par = {"M0": "-", "M1": f"a = {q(np.exp(boots['M1'][:, 0]))}", "M2": f"b = {q(np.exp(boots['M2'][:, 0]))}",
           "M3": f"c = {q(np.exp(boots['M3'][:, 0]))}, p = {q(np.exp(boots['M3'][:, 1]))}",
           "M4": "alpha: see table 2", "M5": f"p = {q(np.exp(boots['M5'][:, ng]))}; alpha: see table 2",
           "F1": f"a = {coef_f1[0]:.2f}", "F4": "alpha: see table 2"}
    for m in models + field_models:
        L.append(f"| {m} | {forms[m]} | {par[m]} | {cv[m]['r2']:.3f} | {cv[m]['rel']:.3f} |")
    L += ["", "## 2  Group weights alpha_t (fit on all data; 95% bootstrap over photos for the L-level models)\n",
          "| group | cues | M4 (L level) | M5 (L level, with p) | F4 (field level) |", "|---|---|---|---|---|"]
    for i, g in enumerate(groups):
        flag = " *" if counts[g] < MIN_GROUP else ""
        L.append(f"| {g}{flag} | {counts[g]} | {q(np.exp(boots['M4'][:, i]))} | {q(np.exp(boots['M5'][:, i]))} | {coef_f4[i]:.2f} |")
    L.append(f"\n\\* fewer than {MIN_GROUP} cues: weight not reliable.")

    # ---- 2 M3 per eps ------------------------------------------------------------------------------------------
    L += ["", "## 3  M3 refit per eps: p and c against eps (95% bootstrap over photos)\n",
          "| eps | p | c | held-out R^2 (M3) | held-out R^2 (M1) | held-out R^2 (M2) |", "|---|---|---|---|---|---|"]
    per_eps = []
    for e in eps_list:
        sub = [o for o in obs if o["eps"] == e]
        b = bootstrap(sub, groups, "M3", np.random.default_rng(SEED))
        cv_e, _, _ = cross_validate(sub, groups, ["M1", "M2", "M3"], [], np.random.default_rng(SEED))
        per_eps.append(dict(eps=e, p=np.exp(b[:, 1]).tolist(), c=np.exp(b[:, 0]).tolist(), cv=cv_e))
        L.append(f"| {e:g} | {q(np.exp(b[:, 1]))} | {q(np.exp(b[:, 0]))} | {cv_e['M3']['r2']:.3f} | {cv_e['M1']['r2']:.3f} | {cv_e['M2']['r2']:.3f} |")

    # ---- 3 true cues ---------------------------------------------------------------------------------------------
    cv_t, pred_t, y_t = cross_validate(true, groups, models, field_models, np.random.default_rng(SEED))
    boots_t = {m: bootstrap(true, groups, m, np.random.default_rng(SEED)) for m in ("M1", "M2", "M3", "M4")}
    L += ["", f"## 4  Check: the true cues of the original photo ({len(true)} photos, one observation each)\n",
          "| model | parameters | held-out R^2 | median rel. error |", "|---|---|---|---|"]
    par_t = {"M0": "-", "M1": f"a = {q(np.exp(boots_t['M1'][:, 0]))}", "M2": f"b = {q(np.exp(boots_t['M2'][:, 0]))}",
             "M3": f"c = {q(np.exp(boots_t['M3'][:, 0]))}, p = {q(np.exp(boots_t['M3'][:, 1]))}",
             "M4": "alpha: " + ", ".join(f"{g} {q(np.exp(boots_t['M4'][:, i]))}" for i, g in enumerate(groups) if counts[g] >= MIN_GROUP),
             "M5": "-", "F1": f"a = {field_fit(true, groups, False)[0]:.2f}",
             "F4": "alpha: " + ", ".join(f"{g} {c:.2f}" for g, c in zip(groups, field_fit(true, groups, True)) if counts[g] >= MIN_GROUP)}
    for m in models + field_models:
        L.append(f"| {m} | {par_t[m]} | {cv_t[m]['r2']:.3f} | {cv_t[m]['rel']:.3f} |")

    # ---- hypotheses ----------------------------------------------------------------------------------------------
    p_lo = np.percentile(np.exp(boots["M3"][:, 1]), 2.5)
    L += ["", "## 5  Hypotheses\n",
          f"- H1 (p > 1, M3 beats M1 out of sample): p interval lower end {p_lo:.2f} -> {'holds' if p_lo > 1 else 'fails'}; "
          f"held-out R^2 M3 {cv['M3']['r2']:.3f} vs M1 {cv['M1']['r2']:.3f} vs M2 {cv['M2']['r2']:.3f}.",
          f"- H2 (group weights add < 0.02 R^2): M4 - M1 = {cv['M4']['r2'] - cv['M1']['r2']:+.3f}, M5 - M3 = {cv['M5']['r2'] - cv['M3']['r2']:+.3f}, "
          f"F4 - F1 = {cv['F4']['r2'] - cv['F1']['r2']:+.3f}.",
          f"- H3 (true cues, same order of p): decoys p = {q(np.exp(boots['M3'][:, 1]))}, true cues p = {q(np.exp(boots_t['M3'][:, 1]))}."]
    (HERE / "ANALYSIS_fit.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    stats = dict(groups=groups, counts=counts, cv=cv, cv_true=cv_t,
                 params={m: full[m].tolist() for m in models}, field=dict(F1=coef_f1.tolist(), F4=coef_f4.tolist()),
                 boots={m: b.tolist() for m, b in boots.items()}, boots_true={m: b.tolist() for m, b in boots_t.items()},
                 per_eps=per_eps)
    (HERE / "fit_stats.json").write_text(json.dumps(stats), encoding="utf-8")
    print("\n".join(L))
    figure(obs, y, pred, per_eps, groups, counts, boots, coef_f4, y_t, pred_t)


def figure(obs, y, pred, per_eps, groups, counts, boots, coef_f4, y_t, pred_t):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plotstyle as P
    P.apply_style(paper=True)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    ax = axs[0]
    Y = np.exp(y)
    for m, col, name in (("M1", "#78909C", "M1  a·sum"), ("M2", P.BLUE, "M2  b·max"), ("M3", P.RED, "M3  c·p-norm")):
        ax.scatter(pred[m], Y, s=5, alpha=0.35, color=col, lw=0, label=f"{name}  (held-out R² {score(y, pred[m])['r2']:.2f})")
    lim = (min(Y.min(), 0.02), Y.max() * 1.1)
    ax.plot(lim, lim, color=P.INK, lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("predicted L_all from the single-cue mPLs (held-out)", fontsize=10)
    ax.set_ylabel("measured L_all of the full release", fontsize=10)
    ax.set_title("A  Each observation (photo × ε × draw), decoys", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax = axs[1]
    e = np.array([r["eps"] for r in per_eps])
    pm = np.array([np.median(r["p"]) for r in per_eps])
    lo = np.array([np.percentile(r["p"], 2.5) for r in per_eps])
    hi = np.array([np.percentile(r["p"], 97.5) for r in per_eps])
    ax.fill_between(e, lo, hi, color=P.RED, alpha=0.15, lw=0)
    ax.plot(e, pm, color=P.RED, lw=2.2, marker="o", ms=5, label="p per ε (95% bootstrap)")
    pa = np.exp(boots["M3"][:, 1])
    ax.axhline(np.median(pa), color=P.RED, lw=1.2, ls="--", label=f"p pooled over ε = {np.median(pa):.2f}")
    ax.axhline(1, color=P.INK, lw=1, ls=":")
    ax.annotate("p = 1: additive", (e[-1], 1), xytext=(0, 4), textcoords="offset points", ha="right", fontsize=9, color=P.INK)
    ax.set_xlabel("ε (nats / 1000 km)", fontsize=10)
    ax.set_ylabel("exponent p of  L_all = c·(Σ_k L_k^p)^{1/p}", fontsize=10)
    ax.set_ylim(0, 12)
    ax.set_title("B  How far from the sum towards the max", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax = axs[2]
    xs = np.arange(len(groups))
    a4 = np.exp(boots["M4"])
    m4 = np.median(a4, 0)
    ax.bar(xs - 0.2, m4, width=0.38, color=P.BLUE, alpha=0.85, label="M4: L_all = Σ α_t L_k")
    ax.errorbar(xs - 0.2, m4, yerr=[m4 - np.percentile(a4, 2.5, 0), np.percentile(a4, 97.5, 0) - m4], fmt="none", ecolor=P.INK, capsize=2, lw=0.9)
    ax.bar(xs + 0.2, coef_f4, width=0.38, color=P.ORANGE, alpha=0.85, label="F4: F_all = Σ α_t F_k (fields)")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{g}\n(n={counts[g]})" for g in groups], rotation=60, ha="right", fontsize=7.5)
    ax.axhline(1, color=P.INK, lw=1, ls=":")
    ax.set_ylabel("weight α_t of the cue group", fontsize=10)
    ax.set_title("C  Group weights (95% bootstrap over photos)", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8.5)
    for a in axs:
        a.grid(color="#ECEFF1", lw=0.6)
        a.set_axisbelow(True)
    fig.suptitle("Fitting L_all = f(L_1, …, L_n): 150 photos, 9 ε, 4 draws (frozen GeoCLIP attacker, loc200 run)",
                 fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        P.save(fig, str(HERE / f"fig_fit.{ext}"), dpi=180)


if __name__ == "__main__":
    main()
