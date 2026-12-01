"""Step 3c (mechanism A): what the frozen attacker reads from the releases of protect_a_render.py.

Fixed before the results were looked at (2026-10-13):
  belief     q = softmax(GeoCLIP score / 1.33) over the photo's candidate set (the same model at every eps)
  prior      belief on the reference R (the release at eps -> 0, same seeds)
  posterior  belief on the release
  field      F(c) = log posterior(c) - log prior(c)
  mPL        mean over all pairs of candidates of |F(a) - F(b)| / d(a, b), nats / 1000 km  (as protect_model_read.py)
  Per photo and eps: mean over the 4 releases.  Over photos: median, and every photo is drawn (10 photos).
  mPL is compared with eps (the line mPL = eps); it is not required to stay below it.

Readings
  1  mPL against eps
  1b the same with the largest pair instead of the mean over pairs (added 2026-10-13 at the user's request, after the
     mean had been seen; the definition is the one of protect_model_read.py), and how far apart that pair is
  2  by distance between the two places of a pair (the bands of check_floor.py): mean |F(a) - F(b)| in nats
  3  signed, by scale: F(true place) - mean F(ring at r km), r = 1 ... 3000 km
  4  how far the release is from the reference in pixels (mean absolute difference inside the sensitive regions)
Prediction stated before the run: a release tells apart places further apart than about the bandwidth 2000 / eps km
and not closer ones, so reading 3 should be near zero at scales below the bandwidth and positive above it, and the
smallest scale with evidence should move down as eps grows.  If readings 1 and 3 do not move with eps, A fails.

Comparisons on the same photos: the unprotected photo against the same prior; the earlier mechanism
(protect_render.py: 16 nearest photos, erase prior; numbers of protect_model_read.py).

Corpus variant (protect_a_render.py --corpus loc200): the same readings on RUNS/protect_a_loc200; the prior is that
variant's own reference (uniform mean of the photos kept).  Outputs carry the folder name.

  python protect_a_analyze.py [--corpus loc200]
      -> ANALYSIS_<folder>.md, <folder>_stats.json, fig_<folder>.png, fig_<folder>_max.png, fig_<folder>_examples.png
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cue_scale_pilot_20261005"))
import common as C  # noqa: E402

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import protect_model_read as OLD  # noqa: E402
from cue_table import load_table, sensitive_mask  # noqa: E402
from segment import RUNS, original  # noqa: E402

TAU = 1.33
XMAX = 10
R = np.array(C.RADII)
NR = 1 + len(C.RADII) * C.BEARINGS
BANDS = [(0, 10, "under 10 km"), (10, 100, "10-100 km"), (100, 1000, "100-1000 km"), (1000, 1e9, "over 1000 km")]


def analyse(p, folder="protect_a"):
    from PIL import Image
    key = p["key"]
    z = np.load(RUNS / f"{folder}_scores" / f"{key}.npz")
    meta = json.loads((RUNS / folder / key / "meta.json").read_text(encoding="utf-8"))
    lp = {f: C.logsoftmax(s / TAU) for f, s in zip(z["files"], z["scores"])}
    kind = list(z["kind"])
    D = C.pairwise_km(z["gps"])
    ia, ib = np.triu_indices(len(D), k=1)
    d = D[ia, ib] / 1000.0
    rings = np.array([[k == f"ring{r}" for k in kind[:NR]] for r in R])
    on = [(d * 1000 > lo) & (d * 1000 <= hi) for lo, hi, _ in BANDS]
    mask = sensitive_mask(key)
    ref = np.array(Image.open(RUNS / folder / key / "ref.png").convert("RGB")).astype(float)

    def read(F):
        gap = np.abs(F[ia] - F[ib])
        k = int(np.argmax(gap / d))
        return (float((gap / d).mean()), [float(gap[m].mean()) for m in on], [float(F[0] - F[:NR][m].mean()) for m in rings],
                float(gap[k] / d[k]), float(d[k] * 1000), float(gap[k]))

    eps, draws = meta["eps"], meta["draws"]
    mpl, band, toward = np.zeros((len(eps), draws)), np.zeros((len(eps), draws, len(BANDS))), np.zeros((len(eps), draws, len(R)))
    pix, km = np.zeros((len(eps), draws)), np.zeros((len(eps), draws))
    mx, mx_km, mx_nats = np.zeros((len(eps), draws)), np.zeros((len(eps), draws)), np.zeros((len(eps), draws))
    for name, m in meta["releases"].items():
        i, r = eps.index(m["eps"]), m["draw"]
        mpl[i, r], band[i, r], toward[i, r], mx[i, r], mx_km[i, r], mx_nats[i, r] = read(lp[name] - lp["ref.png"])
        img = np.array(Image.open(RUNS / folder / key / name).convert("RGB")).astype(float)
        pix[i, r] = np.abs(img - ref)[mask].mean()
        km[i, r] = np.median(m["decoy_km"])
    o_mpl, o_band, o_toward, o_max, o_max_km, _ = read(lp["original.png"] - lp["ref.png"])
    first = {m["eps"]: name for name, m in meta["releases"].items() if m["draw"] == 0}
    out = dict(key=key, eps=eps, cues=len(meta["cues"]), first=[first[e] for e in eps], mpl=mpl.mean(1).tolist(), mpl_draws=mpl.tolist(),
               band=band.mean(1).tolist(), toward=toward.mean(1).tolist(), pix=pix.mean(1).tolist(), km=km.mean(1).tolist(),
               orig_mpl=o_mpl, orig_band=o_band, orig_toward=o_toward, max=mx.mean(1).tolist(),
               max_km=np.median(mx_km, 1).tolist(), max_nats=mx_nats.mean(1).tolist(), orig_max=o_max, orig_max_km=o_max_km)
    f = RUNS / "protect_scores" / f"{key}.npz"
    if f.exists():
        old = OLD.analyse(np.load(f))
        out["old_mpl"] = [old["mean"][int(np.argmin(np.abs(OLD.EPS - e)))] for e in eps]
        out["old_max"] = [old["max"][int(np.argmin(np.abs(OLD.EPS - e)))] for e in eps]
    return out


def main(variant="all"):
    folder = "protect_a" if variant == "all" else f"protect_a_{variant}"
    rows = [analyse(p, folder) for p in load_table() if (RUNS / f"{folder}_scores" / f"{p['key']}.npz").exists()]
    eps = rows[0]["eps"]
    hi = eps.index(20) if 20 in eps else len(eps) - 1                    # the "large eps" of the counts below
    G = lambda k: np.array([r[k] for r in rows if k in r])  # noqa: E731  (old_*: only photos the earlier mechanism ran on)
    n_old = sum("old_mpl" in r for r in rows)
    M, B, T, P = G("mpl"), G("band"), G("toward"), G("pix")
    med = lambda x: np.median(x, 0)  # noqa: E731
    L = [f"# Mechanism A, {len(rows)} photos ({sum(r['cues'] for r in rows)} sensitive regions, one decoy per region, "
         f"{len(rows[0]['mpl_draws'][0])} releases per eps), public photos: {variant}\n",
         "Definitions in protect_a_analyze.py.  One frozen attacker (GeoCLIP) at every eps; prior = belief on the reference "
         "(the release at eps -> 0).  mPL in nats / 1000 km, mean over place pairs, mean over releases, median over photos.\n",
         "## 1  mPL against eps\n",
         "| eps | bandwidth 2000/eps (km) | median decoy distance (km) | mPL, mechanism A [min, max over photos] | mPL / eps | "
         f"earlier mechanism ({n_old} photos it was run on) | pixels changed vs reference (0-255) |", "|---|---|---|---|---|---|---|"]
    for i, e in enumerate(eps):
        L.append(f"| {e:g} | {2000 / e:.0f} | {med(G('km'))[i]:.0f} | {med(M)[i]:.2f} [{M[:, i].min():.2f}, {M[:, i].max():.2f}] | "
                 f"{med(M)[i] / e:.2f} | {med(G('old_mpl'))[i]:.2f} | {med(P)[i]:.1f} |")
    up = [int(np.sum(np.diff(m) > 0)) for m in M]
    rho = [float(np.corrcoef(np.argsort(np.argsort(m)), np.arange(len(eps)))[0, 1]) for m in M]
    L += [f"\n- unprotected photo against the same prior: {np.median(G('orig_mpl')):.2f}",
          f"- photos whose mPL is higher at eps {eps[-1]:g} than at eps {eps[0]:g}: {int(np.sum(M[:, -1] > M[:, 0]))} / {len(rows)}; "
          f"at eps {eps[hi]:g} than at eps 1: {int(np.sum(M[:, hi] > M[:, eps.index(1)]))} / {len(rows)}",
          f"- rank correlation of mPL with eps within a photo: median {np.median(rho):+.2f}, range {min(rho):+.2f} to {max(rho):+.2f}; "
          f"grid steps on which mPL rises: median {np.median(up):.0f} of {len(eps) - 1}",
          "\n## 1b  Largest pair instead of the mean over pairs\n",
          "| eps | max mPL, mechanism A [min, max over photos] | max mPL / eps | that pair: distance apart (km) | that pair: "
          f"change of log-odds (nats) | earlier mechanism ({n_old} photos it was run on) |", "|---|---|---|---|---|---|"]
    X = G("max")
    for i, e in enumerate(eps):
        L.append(f"| {e:g} | {med(X)[i]:.0f} [{X[:, i].min():.0f}, {X[:, i].max():.0f}] | {med(X)[i] / e:.0f} | "
                 f"{med(G('max_km'))[i]:.2f} | {med(G('max_nats'))[i]:.2f} | {med(G('old_max'))[i]:.0f} |")
    rho = [float(np.corrcoef(np.argsort(np.argsort(m)), np.arange(len(eps)))[0, 1]) for m in X]
    L += [f"\n- unprotected photo against the same prior: {np.median(G('orig_max')):.0f} "
          f"(pair {np.median(G('orig_max_km')):.2f} km apart)",
          f"- photos whose max mPL is higher at eps {eps[-1]:g} than at eps {eps[0]:g}: {int(np.sum(X[:, -1] > X[:, 0]))} / {len(rows)}; "
          f"at eps {eps[hi]:g} than at eps 1: {int(np.sum(X[:, hi] > X[:, eps.index(1)]))} / {len(rows)}",
          f"- rank correlation of max mPL with eps within a photo: median {np.median(rho):+.2f}, range {min(rho):+.2f} to {max(rho):+.2f}",
          "\n## 2  By distance between the two places of a pair: mean |change of log-odds| (nats)\n",
          "| eps | " + " | ".join(b[2] for b in BANDS) + " |", "|---|" + "---|" * len(BANDS)]
    for i, e in enumerate(eps):
        L.append(f"| {e:g} | " + " | ".join(f"{v:.2f}" for v in med(B)[i]) + " |")
    L.append("| unprotected photo | " + " | ".join(f"{v:.2f}" for v in med(G("orig_band"))) + " |")
    L += ["\n## 3  Signed: evidence for the true place against places r km away (nats; mean over photos)\n",
          "| eps | bandwidth (km) | " + " | ".join(f"{r} km" for r in R) + " |", "|---|---|" + "---|" * len(R)]
    for i, e in enumerate(eps):
        L.append(f"| {e:g} | {2000 / e:.0f} | " + " | ".join(f"{v:+.2f}" for v in T.mean(0)[i]) + " |")
    L.append("| unprotected photo | | " + " | ".join(f"{v:+.2f}" for v in G("orig_toward").mean(0)) + " |")
    L += ["\n## Per photo: max mPL at each eps\n", "| photo | regions | " + " | ".join(f"{e:g}" for e in eps) + " | unprotected |",
          "|---|---|" + "---|" * (len(eps) + 1)]
    for r in rows:
        L.append(f"| {r['key']} | {r['cues']} | " + " | ".join(f"{v:.0f}" for v in r["max"]) + f" | {r['orig_max']:.0f} |")
    L += ["\n## Per photo: mPL at each eps\n","| photo | regions | " + " | ".join(f"{e:g}" for e in eps) + " | unprotected |",
          "|---|---|" + "---|" * (len(eps) + 1)]
    for r in rows:
        L.append(f"| {r['key']} | {r['cues']} | " + " | ".join(f"{v:.2f}" for v in r["mpl"]) + f" | {r['orig_mpl']:.2f} |")
    (HERE / f"ANALYSIS_{folder}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (HERE / f"{folder}_stats.json").write_text(json.dumps(rows), encoding="utf-8")
    print("\n".join(L))
    figure(rows, eps, M, B, T, P, G, folder)
    figure_max(rows, eps, G, folder)
    examples(rows, eps, folder)


def figure(rows, eps, M, B, T, P, G, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from belief_elicit import plotstyle as S
    S.apply_style(paper=True)
    eps = np.array(eps)
    sel = eps <= XMAX
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 8.6))

    ax = axs[0, 0]
    ax.plot([0, XMAX], [0, XMAX], color="#9E9E9E", lw=1.4, ls="--", label="mPL = ε")
    for m in M:
        ax.plot(eps[sel], m[sel], color=S.RED, lw=0.8, alpha=0.3)
    ax.plot(eps[sel], np.median(M, 0)[sel], color=S.RED, lw=2.4, marker="o", ms=4, label="mechanism A (median; thin: each photo)")
    ax.plot(eps[sel], np.median(G("old_mpl"), 0)[sel], color="#78909C", lw=1.8, marker="s", ms=3.5,
            label=f"earlier mechanism ({len(G('old_mpl'))} of the photos)")
    ax.axhline(np.median(G("orig_mpl")), color="#455A64", lw=1.6, ls=":", label="unprotected photo")
    ax.set_ylim(0, max(8, 1.1 * np.median(G("orig_mpl"))))
    ax.set_xlabel("ε (nats / 1000 km)")
    ax.set_ylabel("mPL, mean over place pairs (nats / 1000 km)")
    ax.set_title("a  mPL read from the frozen attacker", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    ax = axs[0, 1]
    ax.plot(eps[sel], np.median(P, 0)[sel], color=S.INK, lw=2.2, marker="o", ms=4)
    for m in P:
        ax.plot(eps[sel], m[sel], color=S.INK, lw=0.8, alpha=0.2)
    ax.set_ylim(0, None)
    ax.set_xlabel("ε (nats / 1000 km)")
    ax.set_ylabel("mean |pixel difference| inside the regions (0-255)")
    ax.set_title("b  How far the release is from the reference (ε → 0)", loc="left", fontsize=10.5)

    ax = axs[1, 0]
    for j, col in enumerate(["#90CAF9", "#42A5F5", "#1E88E5", "#0D47A1"]):
        ax.plot(eps[sel], np.median(B, 0)[sel, j], color=col, lw=2.2, marker="o", ms=3.5, label=f"places {BANDS[j][2]} apart")
    ax.set_ylim(0, None)
    ax.set_xlabel("ε (nats / 1000 km)")
    ax.set_ylabel("mean |change of log-odds| of a pair (nats)")
    ax.set_title("c  Which pairs of places the release moves", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    ax = axs[1, 1]
    x = np.arange(len(R))
    show = [e for e in (0.05, 1, 5, 10, 20, 50) if e in eps]
    ramp = plt.get_cmap("Reds")(np.linspace(0.35, 1.0, len(show)))
    for e, col in zip(show, ramp):
        i = int(np.flatnonzero(eps == e)[0])
        ax.plot(x, T.mean(0)[i], color=col, lw=2.0, marker="o", ms=3.5, label=f"ε = {e:g}  (bandwidth {2000 / e:,.0f} km)")
    ax.plot(x, G("orig_toward").mean(0), color="#455A64", lw=1.6, ls=":", label="unprotected photo")
    ax.axhline(0, color="#9E9E9E", lw=0.8)
    ax.set_xticks(x, [f"{r}" for r in R])
    ax.set_xlabel("against places r km away from the true place")
    ax.set_ylabel("evidence added for the true place (nats)")
    ax.set_title("d  Signed evidence for the true place, by scale", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for ax in axs.ravel():
        ax.grid(color="#ECEFF1", lw=0.6)
        ax.set_axisbelow(True)
    for ax in (axs[0, 0], axs[0, 1], axs[1, 0]):
        ax.set_xlim(0, XMAX)
    fig.suptitle(f"Mechanism A (one decoy per sensitive region, content bandwidth tied to ε), {len(rows)} photos; "
                 "one frozen GeoCLIP at every ε", fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout()
    S.save(fig, str(HERE / f"fig_{folder}.png"), dpi=200)


def figure_max(rows, eps, G, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from belief_elicit import plotstyle as S
    S.apply_style(paper=True)
    eps = np.array(eps)
    sel = eps <= XMAX
    X, N = G("max"), G("max_nats")
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax = axs[0]
    ax.plot([0, XMAX], [0, XMAX], color="#9E9E9E", lw=1.4, ls="--", label="mPL = ε")
    for m in X:
        ax.plot(eps[sel], m[sel], color=S.RED, lw=0.8, alpha=0.3)
    ax.plot(eps[sel], np.median(X, 0)[sel], color=S.RED, lw=2.4, marker="o", ms=4, label="mechanism A (median; thin: each photo)")
    ax.plot(eps[sel], np.median(G("old_max"), 0)[sel], color="#78909C", lw=1.8, marker="s", ms=3.5,
            label=f"earlier mechanism ({len(G('old_max'))} of the photos)")
    ax.axhline(np.median(G("orig_max")), color="#455A64", lw=1.6, ls=":", label="unprotected photo")
    ax.set_ylim(0, None)
    ax.set_ylabel("mPL, largest place pair (nats / 1000 km)")
    ax.set_title("a  Max mPL read from the frozen attacker", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax = axs[1]
    for m in N:
        ax.plot(eps[sel], m[sel], color=S.BLUE, lw=0.8, alpha=0.3)
    ax.plot(eps[sel], np.median(N, 0)[sel], color=S.BLUE, lw=2.4, marker="o", ms=4)
    ax.set_ylim(0, None)
    ax.set_ylabel("change of log-odds of that pair (nats)")
    ax.set_title(f"b  The pair that gives the max (median {np.median(G('max_km')):.2f} km apart)", loc="left", fontsize=10.5)
    for ax in axs:
        ax.set_xlim(0, XMAX)
        ax.set_xlabel("ε (nats / 1000 km)")
        ax.grid(color="#ECEFF1", lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(f"Mechanism A, largest pair instead of the mean over pairs ({len(rows)} photos)", fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout()
    S.save(fig, str(HERE / f"fig_{folder}_max.png"), dpi=200)


def examples(rows, eps, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from belief_elicit import plotstyle as S
    S.apply_style(paper=True)
    show = [e for e in ((1, 5, 20, 50) if 50 in eps else (1, 5, 10)) if e in eps]
    pick = sorted(rows, key=lambda r: r["key"] != "158307292")[:3]       # the running example first
    fig, axs = plt.subplots(len(pick), 2 + len(show), squeeze=False, figsize=(3.1 * (2 + len(show)), 2.6 * len(pick)))
    for a, r in zip(axs, pick):
        src = RUNS / folder / r["key"]
        cells = [("original", original(r["key"]), f"mPL {r['orig_mpl']:.2f}"), ("reference (ε → 0)", src / "ref.png", "prior")]
        cells += [(f"ε = {e:g}", src / r["first"][eps.index(e)], f"mPL {r['mpl_draws'][eps.index(e)][0]:.2f}") for e in show]
        for ax, (title, path, note) in zip(a, cells):
            ax.imshow(Image.open(path).convert("RGB"))
            ax.set_title(f"{title}   {note}", fontsize=9)
            ax.axis("off")
    fig.suptitle("Mechanism A: original, reference and one release per ε (mPL of that release against the reference)",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    S.save(fig, str(HERE / f"fig_{folder}_examples.png"), dpi=170)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--corpus") + 1] if "--corpus" in sys.argv else "all")
