"""Evidence fields and scale profiles.  The main line uses `Image_` and `logmeanexp` (1_extract_cues/shapley_groups.py);
the rest is the analysis of the earlier cue-scale experiment these definitions come from.

Multiscale cue leakage: fields, profiles, Shapley, nulls, stability, the three pass criteria.

Beliefs.  q_A(z | Y) = softmax(score / tau_A) over the image's candidate set; tau_A minimises the
NLL of the true location on the 100 calibration photos.  A removal state with K inpaintings is
marginalised in belief space: log q(z | Y_-S) = log mean_k q(z | Y_-S^(k)).

Fields (log-belief changes, in nats):
  in-context  Delta_k   = log q(.|Y) - log q(.|Y_-k)
  isolated    Delta^iso = log q(.|Y_-others) - log q(.|Y_-all)
  Shapley     phi_k     = 3-player Shapley value of v(S) = log q(.|only S kept)
  null        Delta_n   = log q(.|Y) - log q(.|Y_-n_k)  (equal-area region on non-cue content)

Scale profile of a field F: P(r) = F(s) - mean_b F(z_{r,b}), the nats by which the region separates
the true location s from the 8 ring points at r km (positive = the region points at s).
mPL profile: lambda(r) = 1000 * max |F(z) - F(z')| / d(z, z') over centre/ring pairs with d >= r.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

C.activate("streetclip")                     # numpy + scipy

import numpy as np  # noqa: E402
from scipy.stats import spearmanr, wilcoxon  # noqa: E402

MODELS = ["geoclip"]                 # single attacker (decided 2026-10-05); "georanker" still works
NR = 1 + len(C.RADII) * C.BEARINGS


def load(model, which):
    out = {}
    for f in sorted((C.RUNS / "scores" / f"{model}_{which}").glob("*.npz")):
        z = np.load(f)
        out[f.stem] = dict(files=list(z["files"]), scores=z["scores"], gps=z["gps"], kind=list(z["kind"]))
    return out


def fit_tau(calib):
    taus = np.exp(np.linspace(np.log(0.05), np.log(20), 200))
    nll = [np.mean([-C.logsoftmax(v["scores"][0] / t)[0] for v in calib.values()]) for t in taus]
    i = int(np.argmin(nll))
    return float(taus[i]), float(nll[i])


def logmeanexp(a, axis=0):
    m = a.max(axis, keepdims=True)
    return (m + np.log(np.exp(a - m).mean(axis, keepdims=True))).squeeze(axis)


class Image_:
    def __init__(self, rec, tau):
        self.lp = {f: C.logsoftmax(s / tau) for f, s in zip(rec["files"], rec["scores"])}
        self.D = C.pairwise_km(rec["gps"][:NR])
        self.kind = rec["kind"][:NR]

    def state(self, name, method="inp", seeds=None):
        if method == "gray":
            return self.lp[f"{name}__gray.png"]
        keys = sorted(k for k in self.lp if k.startswith(f"{name}__inp_s"))
        if seeds is not None:
            keys = [f"{name}__inp_s{s}.png" for s in seeds]
        return logmeanexp(np.stack([self.lp[k] for k in keys]))

    @property
    def orig(self):
        return self.lp["original.png"]

    def profile(self, F):
        return np.array([F[0] - F[:NR][[k == f"ring{r}" for k in self.kind]].mean() for r in C.RADII])

    def lam(self, F):
        F = F[:NR]
        G = np.abs(F[:, None] - F[None, :])
        with np.errstate(divide="ignore", invalid="ignore"):
            R = np.where(self.D > 0, 1000 * G / self.D, 0)
        return np.array([R[self.D >= 0.9 * r].max() for r in C.RADII])


def fields(im, method="inp"):
    """-> dict of per-cue fields for one image (k = 0, 1, 2)."""
    st = lambda S: im.orig if not S else im.state("r" + "".join(map(str, sorted(S))), method)  # noqa: E731
    full = {0, 1, 2}
    v = {}                                             # v(kept set) = log q(.|only kept set present)
    for n in range(4):
        for kept in combinations(range(3), n):
            v[frozenset(kept)] = st(full - set(kept))
    out = {}
    for k in range(3):
        others = full - {k}
        phi = np.zeros_like(im.orig)
        for n in range(3):
            for S in combinations(sorted(others), n):
                w = {0: 1 / 3, 1: 1 / 6, 2: 1 / 3}[n]
                phi += w * (v[frozenset(S) | {k}] - v[frozenset(S)])
        out[k] = dict(ctx=im.orig - st({k}), iso=v[frozenset({k})] - v[frozenset()], shap=phi,
                      null=im.orig - im.state(f"n{k}", method))
    return out


def analyse(model, tau, plan):
    data = load(model, "pilot")
    rows = []
    for p in plan:
        im = Image_(data[p["key"]], tau)
        F_inp, F_gray = fields(im, "inp"), fields(im, "gray")
        for k, cue in enumerate(p["cues"]):
            single = [im.orig - im.state(f"r{k}", seeds=[s]) for s in C.SEEDS_SINGLE]
            halfA = im.orig - im.state(f"r{k}", seeds=C.SEEDS_SINGLE[:4])
            halfB = im.orig - im.state(f"r{k}", seeds=C.SEEDS_SINGLE[4:])
            rows.append(dict(
                key=p["key"], k=k, category=cue["category"], name=cue["name"], frac=cue["frac"],
                null_overlap=p["null_overlap"][k],
                P={n: im.profile(F_inp[k][n]).tolist() for n in ("ctx", "iso", "shap", "null")},
                P_gray={n: im.profile(F_gray[k][n]).tolist() for n in ("ctx", "null")},
                lam={n: im.lam(F_inp[k][n]).tolist() for n in ("ctx", "null", "shap")},
                P_single=[im.profile(f).tolist() for f in single],
                P_halfA=im.profile(halfA).tolist(), P_halfB=im.profile(halfB).tolist(),
                base_true_lp=float(im.orig[0]), base_rank=int((im.orig > im.orig[0]).sum() + 1)))
    return rows


def summarise(model, rows, lines):
    R = np.array(C.RADII)
    P = lambda n: np.array([r["P"][n] for r in rows])  # noqa: E731
    ctx, null, iso, shap = P("ctx"), P("null"), P("iso"), P("shap")
    lines.append(f"\n## {model}  ({len(rows)} cues, {len({r["key"] for r in rows})} images)\n")
    lines.append("Profile P(r) in nats (true location vs ring at r), median over cues [IQR]:\n")
    lines.append("| r km | in-context | null region | ctx - null: median, cues > null, Wilcoxon p | isolated | Shapley | gray ctx | gray null |")
    lines.append("|---|---|---|---|---|---|---|---|")
    gctx = np.array([r["P_gray"]["ctx"] for r in rows])
    gnull = np.array([r["P_gray"]["null"] for r in rows])
    q = lambda a: f"{np.median(a):+.2f} [{np.percentile(a, 25):+.2f}, {np.percentile(a, 75):+.2f}]"  # noqa: E731
    crit1 = {}
    for i, r in enumerate(R):
        d = ctx[:, i] - null[:, i]
        p = wilcoxon(d, alternative="greater").pvalue
        crit1[int(r)] = dict(median_diff=float(np.median(d)), frac_pos=float((d > 0).mean()), p=float(p))
        lines.append(f"| {r} | {q(ctx[:, i])} | {q(null[:, i])} | {np.median(d):+.2f}, {(d > 0).mean():.0%}, {p:.1g} | "
                     f"{q(iso[:, i])} | {q(shap[:, i])} | {q(gctx[:, i])} | {q(gnull[:, i])} |")
    lam_ctx = np.array([r["lam"]["ctx"] for r in rows])
    lam_null = np.array([r["lam"]["null"] for r in rows])
    lines.append("\nmPL profile lambda(r) (nats/1000 km, pairs with d >= r), median in-context vs null:\n")
    lines.append("| r km | " + " | ".join(str(r) for r in R) + " |")
    lines.append("|---|" + "---|" * len(R))
    lines.append("| in-context | " + " | ".join(f"{np.median(lam_ctx[:, i]):.3g}" for i in range(len(R))) + " |")
    lines.append("| null | " + " | ".join(f"{np.median(lam_null[:, i]):.3g}" for i in range(len(R))) + " |")
    lines.append("| cues > own null | " + " | ".join(f"{(lam_ctx[:, i] > lam_null[:, i]).mean():.0%}" for i in range(len(R))) + " |")
    lines.append("| Wilcoxon p | " + " | ".join(f"{wilcoxon(lam_ctx[:, i] - lam_null[:, i], alternative='greater').pvalue:.1g}"
                                             for i in range(len(R))) + " |")
    lines.append("\nUnsigned profile |P(r)| (nats), median in-context vs null:\n")
    lines.append("| r km | " + " | ".join(str(r) for r in R) + " |")
    lines.append("|---|" + "---|" * len(R))
    lines.append("| in-context | " + " | ".join(f"{np.median(np.abs(ctx[:, i])):.2f}" for i in range(len(R))) + " |")
    lines.append("| null | " + " | ".join(f"{np.median(np.abs(null[:, i])):.2f}" for i in range(len(R))) + " |")
    lines.append("| cues > own null | " + " | ".join(f"{(np.abs(ctx[:, i]) > np.abs(null[:, i])).mean():.0%}" for i in range(len(R))) + " |")
    lines.append("| Wilcoxon p | " + " | ".join(f"{wilcoxon(np.abs(ctx[:, i]) - np.abs(null[:, i]), alternative='greater').pvalue:.1g}"
                                             for i in range(len(R))) + " |")
    lam_crit = {int(r): dict(frac=float((lam_ctx[:, i] > lam_null[:, i]).mean()),
                             p=float(wilcoxon(lam_ctx[:, i] - lam_null[:, i], alternative="greater").pvalue))
                for i, r in enumerate(R)}

    # criterion 2: stability of cue rankings within an image, single inpaint vs K=4 marginal
    def scalar(prof):           # mean separation over the r <= 100 km rings
        return float(np.mean(np.asarray(prof)[R <= 100]))
    by_img = {}
    for r in rows:
        by_img.setdefault(r["key"], []).append(r)
    agree_single, agree_marg, rho_single, rho_marg = [], [], [], []
    for cues in by_img.values():
        A = [scalar(c["P_halfA"]) for c in cues]
        B = [scalar(c["P_halfB"]) for c in cues]
        agree_marg.append(np.argmax(A) == np.argmax(B))
        rho_marg.append(spearmanr(A, B)[0])
        for s in range(4):
            a = [scalar(c["P_single"][s]) for c in cues]
            b = [scalar(c["P_single"][s + 4]) for c in cues]
            agree_single.append(np.argmax(a) == np.argmax(b))
            rho_single.append(spearmanr(a, b)[0])
    sA = np.array([scalar(r["P_halfA"]) for r in rows])
    sB = np.array([scalar(r["P_halfB"]) for r in rows])
    s1 = np.concatenate([[scalar(r["P_single"][s]) for r in rows] for s in range(4)])
    s2 = np.concatenate([[scalar(r["P_single"][s + 4]) for r in rows] for s in range(4)])
    crit2 = dict(top_agree_single=float(np.mean(agree_single)), top_agree_marg=float(np.mean(agree_marg)),
                 rho_within_single=float(np.nanmean(rho_single)), rho_within_marg=float(np.nanmean(rho_marg)),
                 retest_r_single=float(np.corrcoef(s1, s2)[0, 1]), retest_r_marg=float(np.corrcoef(sA, sB)[0, 1]),
                 abs_diff_single=float(np.median(np.abs(s1 - s2))), abs_diff_marg=float(np.median(np.abs(sA - sB))))
    lines.append("\nStability (scalar = mean P(r) over r <= 100 km; two independent removals per cue):\n")
    lines.append("| | single inpaint (seed i vs i+4) | K=4 marginal (seeds 0-3 vs 4-7) |")
    lines.append("|---|---|---|")
    lines.append(f"| same top cue within image | {crit2['top_agree_single']:.0%} | {crit2['top_agree_marg']:.0%} |")
    lines.append(f"| within-image Spearman | {crit2['rho_within_single']:.2f} | {crit2['rho_within_marg']:.2f} |")
    lines.append(f"| test-retest r over cues | {crit2['retest_r_single']:.2f} | {crit2['retest_r_marg']:.2f} |")
    lines.append(f"| median abs difference (nats) | {crit2['abs_diff_single']:.2f} | {crit2['abs_diff_marg']:.2f} |")

    # by category: median profile and the scale at which half the 3000-km separation is reached
    lines.append("\nIn-context profile by cue category (median P(r), nats; n = cues):\n")
    lines.append("| category | n | " + " | ".join(f"{r}" for r in R) + " | fine share of abs |")
    lines.append("|---|---|" + "---|" * len(R) + "---|")
    cats = {}
    for r in rows:
        cats.setdefault(r["category"], []).append(r["P"]["ctx"])
    for c, v in sorted(cats.items(), key=lambda kv: -len(kv[1])):
        v = np.array(v)
        med = np.median(v, 0)
        fine = np.median(np.abs(v[:, R <= 30]).mean(1) / np.maximum(1e-9, np.abs(v).mean(1)))
        lines.append(f"| {c} | {len(v)} | " + " | ".join(f"{m:+.2f}" for m in med) + f" | {fine:.2f} |")
    return dict(crit1=crit1, crit1_lambda=lam_crit, crit2=crit2)


def main():
    plan = json.loads((C.RUNS / "plan.json").read_text(encoding="utf-8"))
    lines, out = ["# Multiscale cue leakage pilot: analysis\n"], {}
    for model in MODELS:
        calib = load(model, "calib")
        tau, nll = fit_tau(calib)
        res = []
        for v in calib.values():
            s = v["scores"][0][:NR] / tau
            res.append([s[0] - s[1:][[k == f"ring{r}" for k in v["kind"][1:NR]]].mean() for r in C.RADII])
        res = np.array(res)
        lines.append(f"\n{model}: tau = {tau:.3g} (calibration NLL {nll:.2f} over ~{len(next(iter(calib.values()))['kind'])} "
                     f"candidates); resolution on 100 YFCC photos, median log-odds true vs ring: "
                     + ", ".join(f"{r} km {m:+.2f}" for r, m in zip(C.RADII, np.median(res, 0))))
        rows = analyse(model, tau, plan)
        out[model] = dict(tau=tau, rows=rows, **summarise(model, rows, lines))
    if {"georanker", "geoclip"} <= set(out):          # cross-attacker agreement of per-cue profiles
        a = np.array([r["P"]["ctx"] for r in out["georanker"]["rows"]])
        b = np.array([r["P"]["ctx"] for r in out["geoclip"]["rows"]])
        lines.append(f"\n## Cross-attacker agreement (in-context P(r), {len(a)} cues)\n")
        lines.append("| r km | " + " | ".join(str(r) for r in C.RADII) + " |")
        lines.append("|---|" + "---|" * len(C.RADII))
        lines.append("| Spearman | " + " | ".join(f"{spearmanr(a[:, i], b[:, i])[0]:.2f}" for i in range(len(C.RADII))) + " |")
    (C.RUNS / "analysis.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (C.HERE / "ANALYSIS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
