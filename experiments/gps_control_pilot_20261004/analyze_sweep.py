"""mPL against epsilon for local GPS-conditioned regeneration, measured as in Experiment C
(experiments/mpl_eps_expmech/analyze_c_aware.py): mechanism-aware attacker on the region channel.

Mechanism: L' ~ W_eps(.|L) on the 150-location support, W ∝ exp(-eps d / 2), eps in nats / 1000 km.
Release I = the region regenerated as at L' (render_sweep.py); E = the location-free regeneration of the same
region.  The attacker knows the mechanism; the exterior evidence is its prior (q_E) and the region's
likelihood of "rendered at c''" is q_I(c'') / q_E(c''):
    P(L = a | I, E) ∝ q_E(a) Σ_c'' W_eps(c''|a) q_I(c'') / q_E(c'')
mPL(a, b) = |log post-odds − log prior-odds| / d(a, b), mean or max over location pairs, expected over the
release L' ~ W_eps(.|L).  mPL <= eps holds exactly.  The ceiling (a perfect renderer) is the original image's
region evidence q_orig / q_E.  Scores at the attacker's native temperature, as in Experiment C.

  python analyze_sweep.py geoclip [georanker]   -> RUNS/sweep/results_<model>.{json,md}, fig_sweep_<model>.png
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

C.activate("streetclip")                     # numpy + matplotlib

import numpy as np  # noqa: E402

sys.path.insert(0, str(C.ROOT / "experiments/mpl_eps_expmech"))
import expmech as em  # noqa: E402

EPS = np.geomspace(0.05, 50, 37)
ARMS = {"gps_knn": ("GPS kNN photos", "#1E88E5"), "text_city": ("city name (text)", "#FB8C00")}
OLD_C = C.ROOT / "experiments/mpl_eps_expmech/results/main_georanker.json"


def logsoftmax(x):
    x = np.asarray(x, float)
    return x - np.logaddexp.reduce(x, axis=-1, keepdims=True)


def knee(curve):
    half = 0.5 * curve[-1]
    k = int(np.argmax(np.asarray(curve) >= half))
    if k == 0:
        return float(EPS[0])
    x0, x1, y0, y1 = np.log(EPS[k - 1]), np.log(EPS[k]), curve[k - 1], curve[k]
    return float(np.exp(x0 + (half - y0) / (y1 - y0) * (x1 - x0)))


def aware_pairs(logq_release, lqE, W, ia, ib, d):
    ll = logq_release - lqE
    q = np.exp(ll - ll.max())
    m = np.log(W @ q)
    return np.abs(m[ia] - m[ib]) / d


def analyse(model):
    sweep = C.RUNS / "sweep"
    z = np.load(sweep / f"scores_{model}.npz")
    lp = {f: logsoftmax(v) for f, v in zip(z["files"], z["logits"])}
    gallery = json.loads(C.GALLERY.read_text(encoding="utf-8"))
    ids = [g["location_id"] for g in gallery]
    gps = np.array([g["gps"] for g in gallery])
    D = np.array([C.haversine_km(gps[i][None], gps) for i in range(len(gps))])
    ia, ib = em.pair_index(len(gps))
    d = D[ia, ib] / 1000.0
    plan = json.loads((sweep / "plan.json").read_text(encoding="utf-8"))
    out = {}
    for arm in ARMS:
        rows = []
        for p in plan:
            key = p["key"]
            names = [f"{key}_{loc}__{arm}__s21.png" for loc in ids]
            if not all(n in lp for n in names):
                continue
            logq = np.stack([lp[n] for n in names])
            e = np.mean([lp[f"{key}__erase__s{s}.png"] for s in (21, 22)], 0)
            lqE = e - np.logaddexp.reduce(e)
            L = int(np.argmin(C.haversine_km(np.array(p["true_gps"])[None], gps)))
            face = np.abs(em.logodds_pairs(logq - lqE)) / d
            am, ax, fm = [], [], []
            for eps in EPS:
                W = em.mechanism(D, eps)
                w = W[L]
                per = np.stack([aware_pairs(logq[c], lqE, W, ia, ib, d) for c in range(len(ids))])
                am.append(float(w @ per.mean(1)))
                ax.append(float(w @ per.max(1)))
                fm.append(float(w @ face.mean(1)))
            orig_pairs = np.abs(em.logodds_pairs((lp[f"{key}__original__ref.png"] - lqE)[None])[0]) / d
            ext_pairs = np.abs(em.logodds_pairs(lqE[None])[0]) / d
            rows.append(dict(key=key, aware_mean=am, aware_max=ax, face_mean=fm,
                             original_mean=float(orig_pairs.mean()), original_max=float(orig_pairs.max()),
                             exterior_mean=float(ext_pairs.mean()), knee=knee(am), plateau=am[-1],
                             plateau_over_original=am[-1] / orig_pairs.mean()))
        if not rows:
            continue
        A = np.array([r["aware_mean"] for r in rows])
        X = np.array([r["aware_max"] for r in rows])
        out[arm] = dict(n=len(rows), rows=rows,
                        mean_median=np.median(A, 0).tolist(), mean_q25=np.percentile(A, 25, 0).tolist(),
                        mean_q75=np.percentile(A, 75, 0).tolist(), max_median=np.median(X, 0).tolist(),
                        max_q25=np.percentile(X, 25, 0).tolist(), max_q75=np.percentile(X, 75, 0).tolist(),
                        face_mean_median=np.median([r["face_mean"] for r in rows], 0).tolist(),
                        original_mean_median=float(np.median([r["original_mean"] for r in rows])),
                        original_max_median=float(np.median([r["original_max"] for r in rows])),
                        exterior_mean_median=float(np.median([r["exterior_mean"] for r in rows])),
                        knee_median=float(np.median([r["knee"] for r in rows])),
                        plateau_median=float(np.median([r["plateau"] for r in rows])),
                        plateau_over_original_median=float(np.median([r["plateau_over_original"] for r in rows])),
                        monotone=int(sum(np.all(np.diff(r["aware_mean"]) >= -0.01 * max(r["plateau"], 1e-9))
                                         for r in rows)))
    return out


def report(model, res):
    show = [0.05, 0.19, 0.5, 1.1, 1.9, 5, 11, 19, 50]
    idx = [int(np.argmin(np.abs(EPS - e))) for e in show]
    L = [f"# mPL vs epsilon, local GPS-conditioned regeneration, mechanism-aware attacker ({model}), region channel\n",
         "Images: the 12 stage-3 images (a subset of the 42 Experiment-C images); 150-location support; "
         "one release per location; definitions in analyze_sweep.py.\n"]
    for arm, r in res.items():
        L.append(f"\n## {ARMS[arm][0]} ({r['n']} images)\n")
        L.append("| eps | mean-pair mPL median [IQR] | max-pair mPL median [IQR] | face-value mean-pair | bound |")
        L.append("|---|---|---|---|---|")
        for i, e in zip(idx, show):
            L.append(f"| {e} | {r['mean_median'][i]:.3f} [{r['mean_q25'][i]:.3f}, {r['mean_q75'][i]:.3f}] | "
                     f"{r['max_median'][i]:.3f} [{r['max_q25'][i]:.3f}, {r['max_q75'][i]:.3f}] | "
                     f"{r['face_mean_median'][i]:.3f} | {e} |")
        L.append(f"\n- knee eps* (half of the eps=50 mean-pair value): median {r['knee_median']:.2f}")
        L.append(f"- plateau (mean-pair at eps=50): median {r['plateau_median']:.3f} = "
                 f"{100 * r['plateau_over_original_median']:.0f}% of the original image's region evidence "
                 f"(mean-pair {r['original_mean_median']:.3f}, max-pair {r['original_max_median']:.3f})")
        L.append(f"- exterior leakage (erase vs uniform, outside the guarantee): mean-pair {r['exterior_mean_median']:.3f}")
        L.append(f"- monotone curves: {r['monotone']}/{r['n']}")
    text = "\n".join(L) + "\n"
    (C.RUNS / "sweep" / f"results_{model}.md").write_text(text, encoding="utf-8")
    (C.RUNS / "sweep" / f"results_{model}.json").write_text(json.dumps(dict(eps=EPS.tolist(), arms=res)),
                                                            encoding="utf-8")
    (C.HERE / f"SWEEP_{model}.md").write_text(text, encoding="utf-8")
    print(text)


def figure(model, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from belief_elicit import plotstyle as S
    S.apply_style(paper=True)
    old = json.loads(OLD_C.read_text(encoding="utf-8")) if OLD_C.exists() and model == "georanker" else None
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, k, title in ((axs[0], "mean", "mean over location pairs"), (axs[1], "max", "max over location pairs")):
        ax.plot(EPS, EPS, color="#9E9E9E", lw=1.2, label="bound mPL = ε")
        for arm, r in res.items():
            lab, col = ARMS[arm]
            ax.fill_between(EPS, r[f"{k}_q25"], r[f"{k}_q75"], color=col, alpha=0.15, lw=0)
            ax.plot(EPS, r[f"{k}_median"], color=col, lw=2.2, label=f"{lab} (median, {r['n']} images)")
            ax.axhline(r[f"original_{k}_median"], color=col, lw=1, ls=":")
        if old is not None:
            o = old["summary"] if "summary" in old else old
            key = {"mean": "aware_mean", "max": "aware_max"}[k]
            if key in o:
                ax.plot(np.geomspace(0.05, 50, len(o[key]["median"])), o[key]["median"], color="#616161", lw=1.4,
                        ls="--", label="Experiment C: SD1.5 + city descriptors (42 images, 137 cities)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("ε (nats / 1000 km)")
        ax.set_ylabel("mPL (nats / 1000 km)")
        ax.set_title(f"mechanism-aware attacker ({model}), {title}", loc="left", fontsize=10)
        ax.grid(color="#ECEFF1", lw=0.6)
    axs[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.text(0.01, -0.02, "Dotted: the original image's region evidence (ceiling for a perfect renderer).  "
             "Bands: IQR over images.", fontsize=8, color="#616161")
    fig.tight_layout()
    S.save(fig, str(C.HERE / f"fig_sweep_{model}.png"), dpi=200)
    fig.savefig(C.HERE / f"fig_sweep_{model}.pdf", bbox_inches="tight")


def main():
    for model in sys.argv[1:] or ["geoclip"]:
        if not (C.RUNS / "sweep" / f"scores_{model}.npz").exists():
            print("no scores for", model)
            continue
        res = analyse(model)
        report(model, res)
        figure(model, res)


if __name__ == "__main__":
    main()
