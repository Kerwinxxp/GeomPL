"""Bayesian (per-cue, evidence-accumulating) reading of the same frozen GeoCLIP attacker (user, 2026-11-09).

Question: how large is the leakage when the single-cue evidence fields are combined as independent evidence
(naive Bayes), instead of read from the whole-image embedding?  Same data as fit_composition.py: loc200 run,
150 photos with 2-5 sensitive cues, 9 eps x 4 draws; the true cues of the original as the check set.  No new
renders, no new scoring.

Fixed before any number was computed:
  per observation (photo, eps, draw)
    F_k    single-cue field  log q(cue k at its decoy, others as in R) - log q(R)      (as fit_composition)
    F_all  whole-image field of the full release                                        (GeoCLIP reading)
    F_B  = sum_k F_k          naive-Bayes field: GeoCLIP output of each cue taken as its likelihood, multiplied
    L_B  = L(F_B)             its mPL (mean over candidate pairs of |F(a) - F(b)| / d), nats / 1000 km
    L_all, L_k, L_max = max_k L_k, L_sum = sum_k L_k   as before
    A    = L_B / L_sum        alignment of the single-cue fields (1 = all cues push the same way; smaller = cancel)
  summaries   per photo the mean over draws, then median over photos [95% bootstrap over photos, 1000, seed 0]
              of L_B / L_all, L_B / L_max, A, for each eps and pooled; L_B / L_all also by number of cues n
  p-norm fit  L_B = c (sum_k L_k^p)^(1/p) on log L_B (fit as fit_composition.M3), pooled, per eps, true cues;
              interval from the photo bootstrap.  Reference: p = 4.85 [4.16, 5.74] for L_all.
Hypotheses:
  H1  max_k L_k <= L_B <= sum_k L_k on (nearly) every observation, and L_B > L_all (median ratio > 1, interval excludes 1)
  H2  p_B is near 2 at small eps (independent decoy directions) and decreases towards 1 at large eps and on the
      true cues (aligned directions)  -- the fingerprint of additive evidence; in any case p_B << 4.85
  H3  L_B / L_all grows with the number of cues n
Bracket: L_all (whole-image, max-like) underestimates and L_B (independence) overestimates the information-level
leakage of correlated true cues; for small-eps decoys the two coincide with it.

  <uv python 3.12> bayes_composition.py   -> ANALYSIS_bayes.md, bayes_stats.json, fig_bayes.png / .pdf
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
import fit_composition as FC  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

A1 = FC.A1
RESAMPLES, SEED = 1000, 0
P_REF, P_REF_CI = 4.85, (4.16, 5.74)


def enrich(o):
    FB = np.sum(o["F"], axis=0)
    o["L_B"] = A1.read(FB, *o["geom"])[0]
    o["L_max"], o["L_sum"], o["n"] = max(o["L"]), sum(o["L"]), len(o["L"])
    return o


def photo_means(obs, f):
    """mean over draws (and eps if pooled) of f(o), one value per photo -> dict photo -> value."""
    acc = {}
    for o in obs:
        acc.setdefault(o["photo"], []).append(f(o))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def med_ci(values, rng):
    v = np.array(list(values))
    boots = [np.median(v[rng.integers(0, len(v), len(v))]) for _ in range(RESAMPLES)]
    return float(np.median(v)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def fit_p(obs, rng, target="L_B"):
    y = np.log([o[target] for o in obs])
    X = FC.design(obs, sorted({t for o in obs for t in o["t"]}))[1]
    th = FC.fit("M3", y, X, 1)
    photos = sorted({o["photo"] for o in obs})
    idx = {p: [i for i, o in enumerate(obs) if o["photo"] == p] for p in photos}
    bs = []
    for _ in range(RESAMPLES):
        sel = np.concatenate([idx[photos[j]] for j in rng.integers(0, len(photos), len(photos))])
        bs.append(FC.fit("M3", y[sel], FC.subset(X, sel), 1))
    bs = np.exp(np.array(bs))
    pred = FC.predict("M3", th, X, 1)
    r2 = 1 - ((np.log(pred) - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return dict(c=float(np.exp(th[0])), p=float(np.exp(th[1])), p_lo=float(np.percentile(bs[:, 1], 2.5)),
                p_hi=float(np.percentile(bs[:, 1], 97.5)), r2=float(r2))


def fmt(t):
    return f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"


def main():
    from render_single import photos
    keys = [p["key"] for p in photos((2, 3, 4, 5)) if (FC.RUNS / "scores" / f"{p['key']}.npz").exists()]
    obs = [enrich(o) for k in keys for o in FC.load_decoys(k)]
    true = [enrich(FC.load_true(k)) for k in keys]
    pos = [o for o in obs if o["L_all"] > 0 and o["L_B"] > 0 and o["L_max"] > 0]
    eps_list = sorted({o["eps"] for o in obs})
    rng = np.random.default_rng(SEED)
    S = dict(n_photos=len(keys), n_obs=len(obs), n_pos=len(pos))
    md = [f"# Bayesian (per-cue) reading of the frozen attacker: {len(keys)} photos, {len(obs)} observations\n",
          "Definitions and hypotheses in bayes_composition.py.  L_B = L(sum_k F_k).  Per photo mean over draws, "
          "then median over photos [95% bootstrap over photos].  Observations with a zero mPL are dropped from "
          f"ratios ({len(obs) - len(pos)} of {len(obs)}, all at small eps).\n"]

    # ---- 1 the bracket, per eps -------------------------------------------------------------------------------
    rows, S["per_eps"] = [], []
    md += ["## 1  Whole-image reading L_all against the Bayesian reading L_B (nats / 1000 km)\n",
           "| eps | L_all | L_B | max_k L_k | sum_k L_k | L_B / L_all | L_B / max_k L_k | A = L_B / sum_k L_k | obs with max <= L_B <= sum |",
           "|---|---|---|---|---|---|---|---|---|"]
    for e in eps_list + ["pooled"]:
        sub = pos if e == "pooled" else [o for o in pos if o["eps"] == e]
        med = {k: float(np.median(list(photo_means(sub, lambda o, k=k: o[k]).values())))
               for k in ("L_all", "L_B", "L_max", "L_sum")}
        rB = med_ci(photo_means(sub, lambda o: o["L_B"] / o["L_all"]).values(), rng)
        rM = med_ci(photo_means(sub, lambda o: o["L_B"] / o["L_max"]).values(), rng)
        rA = med_ci(photo_means(sub, lambda o: o["L_B"] / o["L_sum"]).values(), rng)
        inb = float(np.mean([o["L_max"] * (1 - 1e-9) <= o["L_B"] <= o["L_sum"] * (1 + 1e-9) for o in sub]))
        S["per_eps"].append(dict(eps=e, **med, ratio_all=rB, ratio_max=rM, align=rA, in_bracket=inb))
        md.append(f"| {e} | {med['L_all']:.2f} | {med['L_B']:.2f} | {med['L_max']:.2f} | {med['L_sum']:.2f} | "
                  f"{fmt(rB)} | {fmt(rM)} | {fmt(rA)} | {100 * inb:.0f}% |")
    t_all = float(np.median([o["L_all"] for o in true])); t_B = float(np.median([o["L_B"] for o in true]))
    tB = med_ci([o["L_B"] / o["L_all"] for o in true], rng); tA = med_ci([o["L_B"] / o["L_sum"] for o in true], rng)
    tM = med_ci([o["L_B"] / o["L_max"] for o in true], rng)
    tin = float(np.mean([o["L_max"] * (1 - 1e-9) <= o["L_B"] <= o["L_sum"] * (1 + 1e-9) for o in true]))
    S["true"] = dict(L_all=t_all, L_B=t_B, ratio_all=tB, ratio_max=tM, align=tA, in_bracket=tin)
    md.append(f"| true cues | {t_all:.2f} | {t_B:.2f} | {np.median([o['L_max'] for o in true]):.2f} | "
              f"{np.median([o['L_sum'] for o in true]):.2f} | {fmt(tB)} | {fmt(tM)} | {fmt(tA)} | {100 * tin:.0f}% |")

    # ---- 2 by number of cues --------------------------------------------------------------------------------------
    md += ["\n## 2  L_B / L_all by number of sensitive cues (pooled over eps)\n", "| n cues | photos | L_B / L_all | A = L_B / sum_k L_k |",
           "|---|---|---|---|"]
    S["by_n"] = []
    for n in sorted({o["n"] for o in pos}):
        sub = [o for o in pos if o["n"] == n]
        rB = med_ci(photo_means(sub, lambda o: o["L_B"] / o["L_all"]).values(), rng)
        rA = med_ci(photo_means(sub, lambda o: o["L_B"] / o["L_sum"]).values(), rng)
        S["by_n"].append(dict(n=n, photos=len({o["photo"] for o in sub}), ratio_all=rB, align=rA))
        md.append(f"| {n} | {len({o['photo'] for o in sub})} | {fmt(rB)} | {fmt(rA)} |")

    # ---- 3 composition exponent of L_B -----------------------------------------------------------------------------
    md += ["\n## 3  Composition exponent: L_B = c (sum_k L_k^p)^(1/p)\n",
           f"Reference for the whole-image reading L_all: p = {P_REF} [{P_REF_CI[0]}, {P_REF_CI[1]}].\n",
           "| data | c | p [95% bootstrap] | R^2 of log |", "|---|---|---|---|"]
    S["p"] = {}
    for name, sub in [("pooled", pos)] + [(f"eps {e}", [o for o in pos if o["eps"] == e]) for e in eps_list] + [("true cues", true)]:
        f = fit_p(sub, np.random.default_rng(SEED))
        S["p"][name] = f
        md.append(f"| {name} | {f['c']:.2f} | {f['p']:.2f} [{f['p_lo']:.2f}, {f['p_hi']:.2f}] | {f['r2']:.3f} |")

    # ---- 4 hypotheses ---------------------------------------------------------------------------------------------
    pooled = S["per_eps"][-1]
    h1 = pooled["in_bracket"] > 0.99 and pooled["ratio_all"][1] > 1
    ps = [S["p"][f"eps {e}"]["p"] for e in eps_list]
    h2 = S["p"]["pooled"]["p_hi"] < P_REF_CI[0] and ps[0] > ps[-1] and S["p"]["true cues"]["p"] < ps[0]
    rn = [b["ratio_all"][0] for b in S["by_n"]]
    h3 = all(a <= b for a, b in zip(rn[:-1], rn[1:]))
    S["hypotheses"] = dict(H1=h1, H2=h2, H3=h3)
    md += ["\n## 4  Hypotheses\n",
           f"- H1 (max <= L_B <= sum on nearly all observations, L_B > L_all): {'holds' if h1 else 'fails'} "
           f"({100 * pooled['in_bracket']:.0f}% in the bracket; L_B / L_all = {fmt(pooled['ratio_all'])}).",
           f"- H2 (p_B << {P_REF}, near 2 at small eps, towards 1 at large eps / true cues): {'holds' if h2 else 'fails'} "
           f"(pooled p_B = {S['p']['pooled']['p']:.2f} [{S['p']['pooled']['p_lo']:.2f}, {S['p']['pooled']['p_hi']:.2f}]; "
           f"eps {eps_list[0]}: {ps[0]:.2f}, eps {eps_list[-1]}: {ps[-1]:.2f}; true cues: {S['p']['true cues']['p']:.2f}).",
           f"- H3 (L_B / L_all grows with n): {'holds' if h3 else 'fails'} ({', '.join(f'n={b['n']}: {b['ratio_all'][0]:.2f}' for b in S['by_n'])})."]
    (HERE / "ANALYSIS_bayes.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (HERE / "bayes_stats.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
    figure(S, eps_list, pos)
    print("\n".join(md[-4:]))


def figure(S, eps_list, pos):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15, 4.4))
    fig.suptitle(f"Two readings of the same frozen GeoCLIP attacker: whole image (L_all) vs per-cue evidence multiplied (L_B)"
                 f"   [{S['n_photos']} photos, 2-5 cues]", fontsize=10.5)
    pe = S["per_eps"][:-1]
    x = [r["eps"] for r in pe]
    a.plot(x, [r["L_sum"] for r in pe], "o-", color="#1F4E79", label="sum_k L_k  (all cues aligned)")
    a.plot(x, [r["L_B"] for r in pe], "o-", color="#C00000", lw=2.2, label="L_B = L(sum_k F_k)  (Bayesian reading)")
    a.plot(x, [r["L_all"] for r in pe], "o-", color="0.25", label="L_all  (whole-image reading)")
    a.plot(x, [r["L_max"] for r in pe], "o--", color="#385723", label="max_k L_k  (strongest cue)")
    a.set_xlabel("ε (nats / 1000 km)"); a.set_ylabel("mPL, median over photos (nats / 1000 km)")
    a.set_title("A   the four quantities against ε", fontsize=10); a.legend(fontsize=8, frameon=False)
    a.set_ylim(bottom=0)

    bn = S["by_n"]
    xs = [d["n"] for d in bn]
    ys = [d["ratio_all"][0] for d in bn]
    err = [[d["ratio_all"][0] - d["ratio_all"][1] for d in bn], [d["ratio_all"][2] - d["ratio_all"][0] for d in bn]]
    b.bar(xs, ys, color="#C00000", width=0.6, yerr=err, capsize=4)
    for d in bn:
        b.text(d["n"], 0.05, f"{d['photos']} photos", ha="center", color="white", fontsize=8)
    b.axhline(1, color="k", ls=":", lw=1)
    b.set_xticks(xs); b.set_xlabel("number of sensitive cues in the photo")
    b.set_ylabel("L_B / L_all   (median over photos, 95% CI)")
    b.set_title("B   how much the whole-image reading misses", fontsize=10)
    b.set_ylim(0, max(ys) * 1.35)

    ps = [S["p"][f"eps {e}"] for e in eps_list]
    c.fill_between(eps_list, [p["p_lo"] for p in ps], [p["p_hi"] for p in ps], color="#C00000", alpha=0.15, lw=0)
    c.plot(eps_list, [p["p"] for p in ps], "o-", color="#C00000", label="p for L_B (Bayesian reading)")
    c.axhspan(*P_REF_CI, color="0.5", alpha=0.2, lw=0)
    c.axhline(P_REF, color="0.25", ls="--", label=f"p for L_all (whole image) = {P_REF}")
    c.axhline(1, color="k", ls=":", lw=1); c.text(eps_list[-1], 1.1, "p = 1: additive", ha="right", fontsize=8)
    c.axhline(2, color="k", ls=":", lw=1); c.text(eps_list[-1], 2.1, "p = 2: independent directions", ha="right", fontsize=8)
    tp = S["p"]["true cues"]
    c.errorbar([eps_list[-1] + 1.0], [tp["p"]], yerr=[[tp["p"] - tp["p_lo"]], [tp["p_hi"] - tp["p"]]], fmt="s",
               color="#B8860B", label="true cues of the original")
    c.set_xlabel("ε (nats / 1000 km)"); c.set_ylabel("exponent p in  L = c·(Σ_k L_k^p)^(1/p)")
    c.set_title("C   how the cues combine under each reading", fontsize=10)
    c.set_ylim(0, 8); c.legend(fontsize=8, frameon=False, loc="upper right")
    for ax in (a, b, c):
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE / "fig_bayes.png", dpi=160); fig.savefig(HERE / "fig_bayes.pdf")


if __name__ == "__main__":
    main()
