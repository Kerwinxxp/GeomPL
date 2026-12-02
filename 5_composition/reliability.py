"""Is the sub-additivity of the true cues real, or regression dilution from noisy single-cue fields?

Decided with the user on 2026-10-25.  The single-cue fields E_k are measured with noise (the inpainting of the removed
cues); the sum S of n of them carries n times that noise while E_all carries one share, so the OLS slope of E_all on S
is biased towards 0, more so for larger n, even if the cues added exactly.  The step-2 coalitions were rendered with
4 seeds, which gives two independent measurements of every field.  Fixed before any number was computed:

  halves      A = seeds 0, 1;  B = seeds 2, 3 (log-mean-exp over the seeds of a half, as the full analysis over 4)
  fields      E_all^h = v(original) - v(none)^h;  E_k^h = v(only k)^h - v(none)^h;  S^h = sum_k E_k^h;  h = A, B
              (other players kept, as analyze_stage2.py part B)
  reliability r_AB = correlation over the candidates of S^A and S^B (per photo); Spearman-Brown to the 4-seed sum:
              r_S = 2 r_AB / (1 + r_AB)
  naive slope b = OLS slope of E_all on S with all 4 seeds (the number of analyze_stage2.py)
  corrected   instrumental-variable slope b_IV = cov(E_all^A, S^B) / cov(S^A, S^B), averaged with the (B, A) version.
              The noise of a half is independent of the other half's, so b_IV is the slope of E_all on the noise-free S:
              it removes the dilution and also the shared-baseline noise (v(none) enters both E_all and S).
              Reported next to b / r_S (the classical correction) as a cross-check.
  readings    per group n = 2 ... 5 and pooled: median [quartiles] of r_AB, b, b_IV; mean b_IV [95% bootstrap over
              photos, 2000 resamples, seed 0]; photos with b_IV < 1; Spearman of b_IV with n (as analyze_stage2.py).
  decision    b_IV close to b: the dilution is negligible and the sub-additivity stands.  b_IV close to 1: the
              sub-additivity was noise.  In between: report b_IV as the estimate.  The decoy fields have no replicate
              renders; the attacker is the same, so the verdict on the true cues is taken to carry over.

  <uv python 3.12> reliability.py   -> ANALYSIS_reliability.md, reliability_stats.json
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
import analyze_stage1 as A1  # noqa: E402  (activates streetclip)

import numpy as np  # noqa: E402

from cue_table import TABLE  # noqa: E402

RUNS_A, TAU = A1.RUNS_A, A1.TAU
HALVES = {"A": ("0", "1"), "B": ("2", "3")}
RESAMPLES, SEED = 2000, 0


def beliefs(key, seeds):
    z = np.load(RUNS_A / "scores" / f"{key}.npz")
    lp, groups = {}, {}
    for f, s in zip(z["files"], z["scores"]):
        f = str(f)
        if f == "original.png":
            lp["original"] = A1.C.logsoftmax(s / TAU)
        elif f.rsplit("_s", 1)[1].split(".")[0] in seeds:
            groups.setdefault(f.split("__")[0][1:], []).append(A1.C.logsoftmax(s / TAU))
    for bits, rows in groups.items():
        M = np.array(rows)
        assert len(M) == len(seeds), (key, bits, len(M))
        lp[bits] = np.log(np.exp(M - M.max(0)).mean(0)) + M.max(0)
    return lp


def fields(key, seeds):
    m = np.load(TABLE / "masks" / f"{key}.npz")
    sel = [int(x) for x in np.flatnonzero(m["selected"])]
    n_players = len(m["selected"])
    others = set(range(n_players)) - set(sel)
    bits = lambda keep: "".join("1" if p in keep else "0" for p in range(n_players))  # noqa: E731
    lp = beliefs(key, seeds)
    none = lp[bits(others)]
    return lp["original"] - none, sum(lp[bits(others | {k})] - none for k in sel), len(sel)


def cov(x, y):
    return float(np.mean((x - x.mean()) * (y - y.mean())))


def analyse(key):
    Ea, Sa, n = fields(key, HALVES["A"])
    Eb, Sb, _ = fields(key, HALVES["B"])
    Ef, Sf, _ = fields(key, HALVES["A"] + HALVES["B"])
    r_ab = float(np.corrcoef(Sa, Sb)[0, 1])
    r_s = 2 * r_ab / (1 + r_ab)
    b = cov(Ef, Sf) / cov(Sf, Sf)
    b_iv = 0.5 * (cov(Ea, Sb) / cov(Sa, Sb) + cov(Eb, Sa) / cov(Sb, Sa))
    return dict(key=key, n=n, r_ab=r_ab, r_s=r_s, b=b, b_corr=b / r_s, b_iv=b_iv)


def main():
    from scipy.stats import spearmanr
    from render_single import photos
    rows = [analyse(p["key"]) for p in photos((2, 3, 4, 5)) if (A1.RUNS / "scores" / f"{p['key']}.npz").exists()]
    ns = np.array([r["n"] for r in rows])
    rng = np.random.default_rng(SEED)
    med = lambda X: f"{np.median(X):.2f} [{np.percentile(X, 25):.2f}, {np.percentile(X, 75):.2f}]"  # noqa: E731
    L = [f"# Regression dilution check, true cues: {len(rows)} photos with 2-5 cues\n",
         "Definitions in reliability.py.  r_AB = split-half reliability of the summed single-cue field S; b = naive OLS "
         "slope (all 4 seeds); b / r_S = classical correction; b_IV = instrumental-variable slope (noise-free S).  "
         "Median [quartiles]; mean b_IV [95% bootstrap].\n",
         "| group | r_AB of S | b (naive) | b / r_S | b_IV | mean b_IV [95%] | photos b_IV < 1 |", "|---|---|---|---|---|---|---|"]
    for name, sel in [(f"{n} cues", ns == n) for n in (2, 3, 4, 5)] + [("3-5 cues pooled", ns >= 3), ("all", ns >= 2)]:
        sub = [r for r, s in zip(rows, sel) if s]
        g = lambda k: np.array([r[k] for r in sub])  # noqa: E731
        idx = rng.integers(0, len(sub), (RESAMPLES, len(sub)))
        bm = g("b_iv")[idx].mean(1)
        L.append(f"| {name} ({len(sub)}) | {med(g('r_ab'))} | {med(g('b'))} | {med(g('b_corr'))} | {med(g('b_iv'))} | "
                 f"{g('b_iv').mean():.2f} [{np.percentile(bm, 2.5):.2f}, {np.percentile(bm, 97.5):.2f}] | "
                 f"{int(np.sum(g('b_iv') < 1))} / {len(sub)} |")
    biv, b = np.array([r["b_iv"] for r in rows]), np.array([r["b"] for r in rows])
    idx = rng.integers(0, len(rows), (RESAMPLES, len(rows)))
    rho = spearmanr(ns, biv).statistic
    bs = np.array([spearmanr(ns[i], biv[i]).statistic for i in idx[:500]])
    L += ["", f"- b_IV against n: Spearman {rho:+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}] "
          f"(naive b: {spearmanr(ns, b).statistic:+.2f})",
          f"- b_IV - b, median over photos: {np.median(biv - b):+.2f}; photos where b_IV > b: {int(np.sum(biv > b))} / {len(rows)}",
          "", "Decision rule (before the run): b_IV close to b -> dilution negligible, sub-additivity stands; "
          "b_IV close to 1 -> it was noise; in between -> b_IV is the estimate."]
    (HERE / "ANALYSIS_reliability.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (HERE / "reliability_stats.json").write_text(json.dumps(rows), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
