"""mPL against epsilon when the attacker takes the model output at face value (does not know the mechanism),
next to the mechanism-aware attacker of analyze_sweep.py.  Same releases, same expectation over L' ~ W_eps(.|L).

  aware        P(a|I,E) ∝ q_E(a) Σ_c'' W_eps(c''|a) q_I(c'')/q_E(c'')    (analyze_sweep.py; <= eps exactly)
  face-region  posterior = q_I (model output on the release), prior = q_E (model output on the location-free
               erase): the belief change caused by the regenerated region, read off the model directly
  face-whole   posterior = q_I, prior = uniform over the 150 locations: the whole image's belief change
mPL(a, b) = |log post-odds − log prior-odds| / d(a, b); mean or max over location pairs.
Reference levels: the original image under each face-value definition.

  python face_value_sweep.py   -> FACE_VALUE.md, fig_face_value.png/.pdf (this folder)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_sweep as AS  # noqa: E402  (activates the environment)
import common as C  # noqa: E402

import numpy as np  # noqa: E402

em = AS.em
EPS = AS.EPS
MODELS = ["geoclip", "georanker"]


def curves(model):
    sweep = C.RUNS / "sweep"
    z = np.load(sweep / f"scores_{model}.npz")
    lp = {f: AS.logsoftmax(v) for f, v in zip(z["files"], z["logits"])}
    gallery = json.loads(C.GALLERY.read_text(encoding="utf-8"))
    ids = [g["location_id"] for g in gallery]
    gps = np.array([g["gps"] for g in gallery])
    D = np.array([C.haversine_km(gps[i][None], gps) for i in range(len(gps))])
    ia, ib = em.pair_index(len(gps))
    d = D[ia, ib] / 1000.0
    Ws = [em.mechanism(D, e) for e in EPS]
    plan = json.loads((sweep / "plan.json").read_text(encoding="utf-8"))
    out = {}
    for arm in AS.ARMS:
        rows = []
        for p in plan:
            key = p["key"]
            logq = np.stack([lp[f"{key}_{loc}__{arm}__s21.png"] for loc in ids])
            e = np.mean([lp[f"{key}__erase__s{s}.png"] for s in (21, 22)], 0)
            lqE = e - np.logaddexp.reduce(e)
            orig = lp[f"{key}__original__ref.png"]
            L = int(np.argmin(C.haversine_km(np.array(p["true_gps"])[None], gps)))
            region = np.abs(em.logodds_pairs(logq - lqE)) / d          # (releases, pairs)
            whole = np.abs(em.logodds_pairs(logq)) / d                 # uniform prior: prior odds = 0
            r = {k: [] for k in ("aware_mean", "aware_max", "region_mean", "region_max", "whole_mean", "whole_max")}
            for W in Ws:
                w = W[L]
                aw = np.stack([AS.aware_pairs(logq[c], lqE, W, ia, ib, d) for c in range(len(ids))])
                for name, arr in (("aware", aw), ("region", region), ("whole", whole)):
                    r[f"{name}_mean"].append(float(w @ arr.mean(1)))
                    r[f"{name}_max"].append(float(w @ arr.max(1)))
            o_region = np.abs(em.logodds_pairs((orig - lqE)[None])[0]) / d
            o_whole = np.abs(em.logodds_pairs(orig[None])[0]) / d
            r.update(orig_region_mean=float(o_region.mean()), orig_region_max=float(o_region.max()),
                     orig_whole_mean=float(o_whole.mean()), orig_whole_max=float(o_whole.max()))
            rows.append(r)
        out[arm] = {k: (np.median([r[k] for r in rows], 0).tolist() if isinstance(rows[0][k], list)
                        else float(np.median([r[k] for r in rows]))) for k in rows[0]}
        out[arm].update({f"{k}_q25": np.percentile([r[k] for r in rows], 25, 0).tolist() for k in rows[0]
                         if isinstance(rows[0][k], list)})
        out[arm].update({f"{k}_q75": np.percentile([r[k] for r in rows], 75, 0).tolist() for k in rows[0]
                         if isinstance(rows[0][k], list)})
        out[arm]["n"] = len(rows)
    return out


def table(res):
    show = [0.05, 0.5, 1.1, 5, 50]
    idx = [int(np.argmin(np.abs(EPS - e))) for e in show]
    L = ["# mPL vs epsilon: model output at face value vs mechanism-aware attacker\n",
         "Local GPS-conditioned regeneration, 12 images, 150-location support, medians over images; "
         "definitions in face_value_sweep.py.  Units nats / 1000 km.\n"]
    for model, by_arm in res.items():
        for arm, r in by_arm.items():
            L.append(f"\n## {model}, {AS.ARMS[arm][0]}\n")
            L.append("| eps | " + " | ".join(str(e) for e in show) + " | original image |")
            L.append("|---|" + "---|" * (len(show) + 1))
            for k, lab in (("aware", "aware"), ("region", "face value, prior = erase"),
                           ("whole", "face value, prior = uniform")):
                for agg in ("mean", "max"):
                    ref = "" if k == "aware" else f"{r[f'orig_{k}_{agg}']:.3g}"
                    L.append(f"| {lab}, {agg}-pair | " + " | ".join(f"{r[f'{k}_{agg}'][i]:.3g}" for i in idx)
                             + f" | {ref} |")
    text = "\n".join(L) + "\n"
    (C.HERE / "FACE_VALUE.md").write_text(text, encoding="utf-8")
    print(text)


def figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from belief_elicit import plotstyle as S
    S.apply_style(paper=True)
    styles = {"aware": ("mechanism-aware", S.BLUE), "region": ("face value, prior = erase", S.ORANGE),
              "whole": ("face value, prior = uniform", S.RED)}
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    arm = "gps_knn"
    for i, model in enumerate(res):
        r = res[model][arm]
        for j, agg in enumerate(("mean", "max")):
            ax = axs[i, j]
            ax.plot(EPS, EPS, color="#9E9E9E", lw=1.2, label="bound mPL = ε")
            for k, (lab, col) in styles.items():
                ax.fill_between(EPS, r[f"{k}_{agg}_q25"], r[f"{k}_{agg}_q75"], color=col, alpha=0.15, lw=0)
                ax.plot(EPS, r[f"{k}_{agg}"], color=col, lw=2.2, label=lab)
                if k != "aware":
                    ax.axhline(r[f"orig_{k}_{agg}"], color=col, lw=1, ls=":")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("ε (nats / 1000 km)")
            ax.set_ylabel("mPL (nats / 1000 km)")
            ax.set_title(f"{model}, {agg} over location pairs", loc="left", fontsize=10)
            ax.grid(color="#ECEFF1", lw=0.6)
    axs[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Local regeneration conditioned on GPS kNN photos (12 images): the attacker who reads the model "
                 "output directly sees a flat mPL", x=0.01, ha="left", fontsize=11)
    fig.text(0.01, -0.01, "Dotted: the original image under the same face-value definition.  Bands: IQR over images.  "
             "Median over images; expectation over the release L' ~ W_eps(.|L).", fontsize=8, color="#616161")
    fig.tight_layout()
    S.save(fig, str(C.HERE / "fig_face_value.png"), dpi=200)
    fig.savefig(C.HERE / "fig_face_value.pdf", bbox_inches="tight")


def main():
    res = {m: curves(m) for m in MODELS if (C.RUNS / "sweep" / f"scores_{m}.npz").exists()}
    (C.RUNS / "sweep" / "face_value.json").write_text(json.dumps(dict(eps=EPS.tolist(), res=res)), encoding="utf-8")
    table(res)
    figure(res)


if __name__ == "__main__":
    main()
