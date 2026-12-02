"""The Shapley way of reading the composition of the true cues (asked by the user on 2026-10-26).

Same data as analyze_stage2.py part B: the step-2 coalition scores (every subset of the players rendered, 4 seeds
marginalised), the n sensitive cues of a photo as the players of a sub-game, the other players kept.
v(T) = log q(. | others kept, cues in T present) - log q(. | others kept, no cue present), a field over the 215
candidates; v(all cues) = E_all.  Fixed before any number was computed:

  Shapley values     phi_k = sum over T containing k of d_T / |T|  (exact, from the Harsanyi dividends below);
                     sum_k phi_k = E_all by efficiency, so the values themselves cannot test additivity.
  three readings     for each cue k, as the pair measure L: alone L(E_k) (no other cue present), Shapley L(phi_k),
                     last-in L(E_all - E_without_k) (its marginal contribution with every other cue present).
                     Alone > Shapley > last-in means the cues are redundant (each is worth less the more are present).
  Harsanyi dividends d_T = sum over U subset of T of (-1)^{|T| - |U|} v(U): the Moebius transform of v.
                     E_all = sum_T d_T; the singletons give S = sum_k E_k; the pairs give I_2; triples and above I_3+.
                     I_2 is the Shapley interaction of the pairs (Grabisch-Roubens) summed; for n = 2 it is exactly
                     the interaction of analyze_original.py.
  decomposition      the OLS slope of E_all on S equals 1 + cov(I_2, S) / var(S) + cov(I_3+, S) / var(S):
                     the dilution split into a pairwise part and a higher-order part.  Also the pair measure of each
                     part, L(S), L(I_2), L(I_3+), and L(E_all).
Grouped by n = 2 ... 5: median [quartiles] over photos (per photo, cue readings averaged over its cues).

  <uv python 3.12> shapley_composition.py   -> ANALYSIS_shapley.md, shapley_stats.json, fig_shapley.png / .pdf
"""
import json
import sys
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
import analyze_stage1 as A1  # noqa: E402  (activates streetclip)
import analyze_original as AO  # noqa: E402
import analyze_stage2 as A2  # noqa: E402

import numpy as np  # noqa: E402

from cue_table import TABLE  # noqa: E402


def analyse(key):
    m = np.load(TABLE / f"masks/{key}.npz")
    sel = [int(x) for x in np.flatnonzero(m["selected"])]
    n, n_players = len(sel), len(m["selected"])
    lp, kind, gps = AO.beliefs(key)
    d, ia, ib, rings = A2.geometry(gps, kind)
    others = set(range(n_players)) - set(sel)
    bits = lambda keep: "".join("1" if p in keep else "0" for p in range(n_players))  # noqa: E731
    none = lp[bits(others)]

    def v(T):
        keep = others | set(T)
        return (lp["original"] if len(keep) == n_players else lp[bits(keep)]) - none
    subsets = [T for r in range(1, n + 1) for T in combinations(sel, r)]
    V = {T: v(T) for T in subsets}
    div = {}
    for T in subsets:
        acc = np.zeros_like(none)
        for r in range(1, len(T) + 1):
            for U in combinations(T, r):
                acc += (-1) ** (len(T) - len(U)) * V[U]
        div[T] = acc
    E_all = V[tuple(sel)]
    assert np.allclose(sum(div.values()), E_all)
    S = sum(div[(k,)] for k in sel)
    I2 = sum(div[T] for T in subsets if len(T) == 2)
    I3 = sum(div[T] for T in subsets if len(T) >= 3) if n >= 3 else np.zeros_like(S)
    phi = {k: sum(div[T] / len(T) for T in subsets if k in T) for k in sel}
    assert np.allclose(sum(phi.values()), E_all)
    L = lambda F: A1.read(F, d, ia, ib, rings)[0]  # noqa: E731
    var = np.var(S)
    alone = [L(V[(k,)]) for k in sel]
    shap = [L(phi[k]) for k in sel]
    last = [L(E_all - V[tuple(j for j in sel if j != k)]) for k in sel]
    return dict(key=key, n=n, alone=float(np.mean(alone)), shapley=float(np.mean(shap)), last_in=float(np.mean(last)),
                shap_over_alone=float(np.mean([s / a for s, a in zip(shap, alone)])),
                last_over_alone=float(np.mean([l / a for l, a in zip(last, alone)])),
                slope=float(np.cov(E_all, S)[0, 1] / var), pair_part=float(np.cov(I2, S)[0, 1] / var),
                higher_part=float(np.cov(I3, S)[0, 1] / var),
                L_all=L(E_all), L_S=L(S), L_I2=L(I2), L_I3=L(I3) if n >= 3 else 0.0)


def main():
    from render_single import photos
    rows = [analyse(p["key"]) for p in photos((2, 3, 4, 5)) if (A1.RUNS / "scores" / f"{p['key']}.npz").exists()]
    ns = np.array([r["n"] for r in rows])
    med = lambda X: f"{np.median(X):.2f} [{np.percentile(X, 25):.2f}, {np.percentile(X, 75):.2f}]"  # noqa: E731
    L = [f"# The Shapley reading of the true cues' composition: {len(rows)} photos with 2-5 cues\n",
         "Definitions in shapley_composition.py.  Median [quartiles] over photos; per photo the cue readings are "
         "averaged over its cues.  Other players kept.\n",
         "## 1  What a cue is worth: alone, Shapley share, last in (pair measure L, nats / 1000 km)\n",
         "| n | photos | alone L(E_k) | Shapley L(phi_k) | last in L(E_all - E_-k) | Shapley / alone | last in / alone | all together L(E_all) |",
         "|---|---|---|---|---|---|---|---|"]
    for n in (2, 3, 4, 5):
        sub = [r for r in rows if r["n"] == n]
        g = lambda k: np.array([r[k] for r in sub])  # noqa: E731
        L.append(f"| {n} | {len(sub)} | {med(g('alone'))} | {med(g('shapley'))} | {med(g('last_in'))} | "
                 f"{med(g('shap_over_alone'))} | {med(g('last_over_alone'))} | {med(g('L_all'))} |")
    L += ["", "## 2  The slope of E_all on the sum of the single cues, split by interaction order\n",
          "slope = 1 + pairwise part + higher-order part (Harsanyi dividends projected on S)\n",
          "| n | slope | pairwise part (I_2) | higher-order part (I_3+) | L(S) | L(I_2) | L(I_3+) | L(E_all) |",
          "|---|---|---|---|---|---|---|---|"]
    for n in (2, 3, 4, 5):
        sub = [r for r in rows if r["n"] == n]
        g = lambda k: np.array([r[k] for r in sub])  # noqa: E731
        L.append(f"| {n} | {med(g('slope'))} | {med(g('pair_part'))} | {med(g('higher_part'))} | {np.median(g('L_S')):.2f} | "
                 f"{np.median(g('L_I2')):.2f} | {np.median(g('L_I3')):.2f} | {np.median(g('L_all')):.2f} |")
    L += ["", "Reading: Shapley values add to the joint by construction; the composition question lives in the dividends. "
          "A negative pairwise part is the dilution of analyze_original.py; a positive higher-order part would mean the "
          "pairwise reading over-states the dilution for 3+ cues (the triple term gives some back)."]
    (HERE / "ANALYSIS_shapley.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (HERE / "shapley_stats.json").write_text(json.dumps(rows), encoding="utf-8")
    print("\n".join(L))
    figure(rows, ns)


def figure(rows, ns):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plotstyle as P
    P.apply_style(paper=True)
    xs = np.array([2, 3, 4, 5])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    w = 0.26
    for j, (k, name, col) in enumerate((("alone", "alone (no other cue)", P.BLUE), ("shapley", "Shapley share", P.PURPLE),
                                        ("last_in", "last in (all other cues present)", P.RED))):
        v = [np.array([r[k] for r in rows if r["n"] == n]) for n in xs]
        m = np.array([np.median(x) for x in v])
        ax1.bar(xs + (j - 1) * w, m, width=w, color=col, alpha=0.85, label=name)
        ax1.errorbar(xs + (j - 1) * w, m, yerr=[m - np.array([np.percentile(x, 25) for x in v]),
                                                 np.array([np.percentile(x, 75) for x in v]) - m], fmt="none", ecolor=P.INK, capsize=2, lw=0.9)
    ax1.plot(xs, [np.median([r["L_all"] for r in rows if r["n"] == n]) for n in xs], color=P.INK, ls="--", marker="o", ms=4, lw=1.4,
             label="all cues together, L(E_all)")
    ax1.set_xticks(xs)
    ax1.set_xlabel("number of sensitive cues", fontsize=10.5)
    ax1.set_ylabel("evidence of one cue, L (nats / 1000 km)", fontsize=10.5)
    ax1.set_title("What one true cue is worth (median over photos, quartiles)", fontsize=10, loc="left")
    ax1.legend(frameon=False, fontsize=8.5)
    pair = [np.array([r["pair_part"] for r in rows if r["n"] == n]) for n in xs]
    high = [np.array([r["higher_part"] for r in rows if r["n"] == n]) for n in xs]
    net = [np.array([r["slope"] - 1 for r in rows if r["n"] == n]) for n in xs]
    for j, (v, name, col) in enumerate(((pair, "pairwise interaction", P.ORANGE), (high, "3rd order and above", P.RED),
                                        (net, "net: slope − 1", P.INK))):
        m = np.array([np.median(x) for x in v])
        ax2.bar(xs + (j - 1) * w, m, width=w, color=col, alpha=0.85, label=name)
        ax2.errorbar(xs + (j - 1) * w, m, yerr=[m - np.array([np.percentile(x, 25) for x in v]),
                                                 np.array([np.percentile(x, 75) for x in v]) - m], fmt="none", ecolor="#607D8B", capsize=2, lw=0.9)
    ax2.axhline(0, color=P.INK, lw=1)
    ax2.annotate("additive = 0", (xs[-1] + 0.4, 0), xytext=(0, 4), textcoords="offset points", ha="right", fontsize=9, color=P.INK)
    ax2.set_xticks(xs)
    ax2.set_xlabel("number of sensitive cues", fontsize=10.5)
    ax2.set_ylabel("contribution to the slope of E_all on the sum of single cues", fontsize=9.5)
    ax2.set_title("The dilution split by interaction order (Harsanyi dividends)", fontsize=10, loc="left")
    ax2.legend(frameon=False, fontsize=8.5, loc="lower left")
    for a in (ax1, ax2):
        a.grid(color="#ECEFF1", lw=0.6)
        a.set_axisbelow(True)
    fig.suptitle("The Shapley reading of how the true cues compose (150 photos, other regions kept)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        P.save(fig, str(HERE / f"fig_shapley.{ext}"), dpi=180)


if __name__ == "__main__":
    main()
