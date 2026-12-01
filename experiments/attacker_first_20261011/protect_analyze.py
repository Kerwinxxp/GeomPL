"""Step 3c: what the protection of the cue table's regions achieves, measured as in the earlier protection
experiment (gps_control_pilot_20261004/analyze_sweep.py): mechanism-aware attacker, region channel.

Mechanism.  L' ~ W_eps(. | L) on the photo's candidate set (true location, rings at 1-3000 km, 150 anchors),
W proportional to exp(-eps d / 2), eps in nats / 1000 km.  Release I = the sensitive regions redrawn as at L';
E = the same regions redrawn with no place condition.  The attacker (GeoCLIP, tau = 1.33, the belief of step 2)
knows the mechanism; what lies outside the protected regions is its prior q_E, and the regions' likelihood of
"redrawn as at c" is q_I(c) / q_E(c):
    P(L = a | I, E) proportional to q_E(a) * sum_c W_eps(c | a) q_I(c) / q_E(c)
mPL(a, b) = |log posterior odds - log prior odds| / d(a, b), mean or max over candidate pairs, in expectation
over the release L' ~ W_eps(. | true location).  mPL <= eps holds by construction.

Also reported, with the evidence profile of step 2 (true location against the ring at r km, nats):
  photo        the original photo
  outside      the photo with the protected regions erased (E): evidence the protection does not touch
Fixed before the results were looked at; nothing is selected on these numbers.

  <uv python 3.12> protect_analyze.py   -> ANALYSIS_protect.md, protect_stats.json
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cue_scale_pilot_20261005"))
import common as C  # noqa: E402

C.activate("streetclip")
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from cue_table import load_table  # noqa: E402
from segment import RUNS  # noqa: E402

TAU = 1.33
EPS = np.geomspace(0.05, 50, 37)
SHOW = [0.05, 0.19, 0.5, 1.1, 1.9, 5, 11, 19, 50]
R = np.array(C.RADII)
NR = 1 + len(C.RADII) * C.BEARINGS


def mechanism(D_km, eps):
    logits = -eps * D_km / 1000.0 / 2.0
    W = np.exp(logits - logits.max(1, keepdims=True))
    return W / W.sum(1, keepdims=True)


def profile(F, kind):
    return np.array([F[0] - F[:NR][[k == f"ring{r}" for k in kind[:NR]]].mean() for r in R])


def analyse(z):
    lp = {f: C.logsoftmax(s / TAU) for f, s in zip(z["files"], z["scores"])}
    kind = list(z["kind"])
    D = C.pairwise_km(z["gps"])
    n = len(D)
    ia, ib = np.triu_indices(n, k=1)
    d = D[ia, ib] / 1000.0
    logq = np.stack([lp[f] for f in z["release"]])                 # row c: belief given the release for candidate c
    lqE = C.logsoftmax(np.mean([lp["erase_s21.png"], lp["erase_s22.png"]], 0))
    like = np.exp((logq - lqE) - (logq - lqE).max(1, keepdims=True))
    mean, mx = [], []
    for eps in EPS:
        W = mechanism(D, eps)
        m = np.log(like @ W.T)                                     # m[c, a] = log sum_c'' W(c''|a) q_c(c'') / q_E(c'')
        per = np.abs(m[:, ia] - m[:, ib]) / d
        mean.append(float(W[0] @ per.mean(1)))
        mx.append(float(W[0] @ per.max(1)))
    orig = np.abs((lp["original.png"] - lqE)[ia] - (lp["original.png"] - lqE)[ib]) / d
    return dict(aware_mean=mean, aware_max=mx, original_mean=float(orig.mean()), original_max=float(orig.max()),
                photo=profile(lp["original.png"], kind).tolist(), outside=profile(lqE, kind).tolist(),
                distinct_releases=len(set(z["release"].tolist())))


def main():
    rows = {}
    for p in load_table():
        f = RUNS / "protect_scores" / f"{p['key']}.npz"
        if f.exists():
            rows[p["key"]] = analyse(np.load(f))
            rows[p["key"]]["area"] = sum(c["area"] for c in p["cues"] if c["selected"])
    A = np.array([r["aware_mean"] for r in rows.values()])
    X = np.array([r["aware_max"] for r in rows.values()])
    idx = [int(np.argmin(np.abs(EPS - e))) for e in SHOW]
    L = [f"# Protection of the cue table's regions (GeoCLIP, {len(rows)} photos)\n",
         "Definitions in protect_analyze.py.  Decoy place + redraw of the sensitive regions; mechanism-aware attacker.\n",
         f"Protected area per photo: median {100 * np.median([r['area'] for r in rows.values()]):.0f}%.  "
         f"Distinct releases per photo: median {np.median([r['distinct_releases'] for r in rows.values()]):.0f} "
         f"for {len(C.RADII) * C.BEARINGS + 151} candidate places.\n",
         "## 1  Leakage of the protected regions against epsilon (nats / 1000 km)\n",
         "| eps | mean over pairs, median [IQR] | max over pairs, median [IQR] | photos with max <= eps |", "|---|---|---|---|"]
    for i, e in zip(idx, SHOW):
        q = lambda M: f"{np.median(M[:, i]):.3f} [{np.percentile(M[:, i], 25):.3f}, {np.percentile(M[:, i], 75):.3f}]"  # noqa: E731
        L.append(f"| {e} | {q(A)} | {q(X)} | {int((X[:, i] <= EPS[i] * (1 + 1e-9)).sum())} / {len(X)} |")
    mono = sum(bool(np.all(np.diff(r["aware_mean"]) >= -0.01 * max(r["aware_mean"][-1], 1e-9))) for r in rows.values())
    L += [f"\n- curves that rise with eps: {mono} / {len(rows)}",
          f"- the same regions unprotected (original photo against E): mean over pairs, median "
          f"{np.median([r['original_mean'] for r in rows.values()]):.3f}; max over pairs, median "
          f"{np.median([r['original_max'] for r in rows.values()]):.1f}",
          "\n## 2  Evidence the protection does not touch\n",
          "Evidence for the true location against the ring at r km (nats), summed over photos.\n",
          "| r km | original photo | outside the protected regions | share left |", "|---|---|---|---|"]
    P = np.array([r["photo"] for r in rows.values()])
    O = np.array([r["outside"] for r in rows.values()])
    for i, r in enumerate(R):
        L.append(f"| {r} | {P[:, i].sum():.1f} | {O[:, i].sum():.1f} | {100 * O[:, i].sum() / P[:, i].sum():.0f}% |")
    (HERE / "protect_stats.json").write_text(json.dumps(dict(eps=EPS.tolist(), photos=rows)), encoding="utf-8")
    (HERE / "ANALYSIS_protect.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
