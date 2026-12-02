"""Check: per-category weights of  L = sum_k alpha_t(k) L_k  by ordinary non-negative least squares on the
ORIGINAL scale (scipy nnls, no intercept), compared with the log-loss fit used in plot_group_weights.py.
Same 5400 rows, same 10 groups, same 1000 photo bootstraps (seed 0).  Also reports which rows dominate the
raw-scale loss.

  <uv python 3.12> nnls_check.py   -> nnls_check.json, prints a table
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
import fit_composition as FC  # noqa: E402
import bayes_composition as BC  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import nnls  # noqa: E402

RESAMPLES, SEED = 1000, 0


def aggregate(obs, groups):
    """A[i, g] = sum of L_k over cues of category g in row i  (so  y ~ A @ alpha)."""
    A = np.zeros((len(obs), len(groups)))
    for i, o in enumerate(obs):
        for L, t in zip(o["L"], o["t"]):
            A[i, groups.index(t)] += L
    return A


def fit_nnls(A, y, rng, photos_of_rows):
    w, _ = nnls(A, y)
    photos = sorted(set(photos_of_rows))
    idx = {p: np.where(np.array(photos_of_rows) == p)[0] for p in photos}
    bs = []
    for _ in range(RESAMPLES):
        sel = np.concatenate([idx[photos[j]] for j in rng.integers(0, len(photos), len(photos))])
        bs.append(nnls(A[sel], y[sel])[0])
    bs = np.array(bs)
    return w, np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)


def main():
    from render_single import photos
    stats = json.loads((HERE / "fit_stats.json").read_text(encoding="utf-8"))
    groups, counts = stats["groups"], stats["counts"]
    gw = json.loads((HERE / "group_weights.json").read_text(encoding="utf-8"))
    keys = [p["key"] for p in photos((2, 3, 4, 5)) if (FC.RUNS / "scores" / f"{p['key']}.npz").exists()]
    obs = [BC.enrich(o) for k in keys for o in FC.load_decoys(k)]
    A = aggregate(obs, groups)
    rows_photo = [o["photo"] for o in obs]
    out = {}
    for target, key in (("L_all", "whole_image"), ("L_B", "bayesian")):
        y = np.array([o[target] for o in obs])
        w, lo, hi = fit_nnls(A, y, np.random.default_rng(SEED), rows_photo)
        resid = (y - A @ w) ** 2
        order = np.argsort(-resid)
        top1 = resid[order[: len(y) // 100]].sum() / resid.sum()
        # common single coefficient on the raw scale
        a_raw = nnls(A.sum(1, keepdims=True), y)[0][0]
        print(f"\n=== target {target}: raw-scale NNLS vs log-loss fit ===")
        print(f"share of squared error carried by the top 1% rows: {top1:.0%};  common a (raw) = {a_raw:.2f}, (log) = {gw['_common_a'][key]:.2f}")
        print(f"{'category':28s} {'n':>4s}   {'NNLS raw':>22s}   {'log-loss':>22s}")
        for i, g in sorted(enumerate(groups), key=lambda ig: -w[ig[0]]):
            lw, llo, lhi = gw[g][key]
            print(f"{g:28s} {counts[g]:4d}   {w[i]:.2f} [{lo[i]:.2f},{hi[i]:.2f}]   {lw:.2f} [{llo:.2f},{lhi:.2f}]")
        out[key] = {g: [float(w[i]), float(lo[i]), float(hi[i])] for i, g in enumerate(groups)}
        out[key]["_common_a_raw"] = float(a_raw)
        out[key]["_top1pct_error_share"] = float(top1)
    (HERE / "nnls_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
