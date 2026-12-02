"""Per-photo view (asked by the user on 2026-10-27): for one photo, the mPL of each single-cue release and of the full
release, against eps, on one axis.  No new numbers: fields as analyze_stage2.py part A (F_k = single-cue release k
against R, F_all = full release against R), mPL = mean-pair measure; per eps the mean over the 4 draws, the band is
the range of the draws.  Cue names = the vocabulary groups of the cue table (meta.json).  No photo thumbnails.

  <uv python 3.12> plot_per_photo.py [key ...]        default: the first photo with 2, 2, 3, 3, 4 and 5 cues (table order)
      -> fig_per_photo.png / .pdf;  --all: one page per 12 photos, fig_per_photo_all_<page>.png (150 photos)
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
import analyze_stage1 as A1  # noqa: E402  (activates streetclip)
import analyze_stage2 as A2  # noqa: E402

import numpy as np  # noqa: E402

RUNS, RUNS_A, TAU = A1.RUNS, A1.RUNS_A, A1.TAU


def curves(key):
    """-> eps, cue names, L_all[eps, draw], L_k[cue][eps, draw]."""
    z = np.load(RUNS / "scores" / f"{key}.npz")
    za = np.load(RUNS_A / "protect_a_loc200_scores" / f"{key}.npz")
    lp = {f: A1.C.logsoftmax(s / TAU) for f, s in zip(z["files"], z["scores"])}
    lpa = {f: A1.C.logsoftmax(s / TAU) for f, s in zip(za["files"], za["scores"])}
    meta = json.loads((RUNS / key / "meta.json").read_text(encoding="utf-8"))
    d, ia, ib, rings = A2.geometry(z["gps"], list(z["kind"]))
    eps, n, draws = meta["eps"], len(meta["cues"]), meta["draws"]
    La, Lk = np.zeros((len(eps), draws)), np.zeros((n, len(eps), draws))
    for name, m in meta["releases"].items():
        i, r = eps.index(m["eps"]), m["draw"]
        La[i, r] = A1.read(lpa[m["full"]] - lpa["ref.png"], d, ia, ib, rings)[0]
        Lk[m["cue"], i, r] = A1.read(lp[name] - lp["ref.png"], d, ia, ib, rings)[0]
    fx = RUNS / "scores_extra" / f"{key}.npz"
    if fx.exists():                                 # draws 4-9 of render_extra.py, appended as extra columns
        zx = np.load(fx)
        lpx = {f: A1.C.logsoftmax(s / TAU) for f, s in zip(zx["files"], zx["scores"])}
        mx = json.loads((RUNS / key / "extra" / "meta.json").read_text(encoding="utf-8"))
        La = np.concatenate([La, np.zeros((len(eps), len(mx["draws"])))], 1)
        Lk = np.concatenate([Lk, np.zeros((n, len(eps), len(mx["draws"])))], 2)
        for name, m in mx["releases"].items():
            i, r = eps.index(m["eps"]), draws + mx["draws"].index(m["draw"])
            F = A1.read(lpx[name] - lpa["ref.png"], d, ia, ib, rings)[0]
            if m["cue"] is None:
                La[i, r] = F
            else:
                Lk[m["cue"], i, r] = F
    return np.array(eps, float), meta["cues"], La, Lk


LEGEND = {"43779838": dict(loc="lower right", bbox_to_anchor=(1, 0.09))}   # where "best" covers a curve


def draw(ax, key, P, legend=True):
    import matplotlib.patheffects as pe
    eps, cues, La, Lk = curves(key)
    cols = [P.BLUE, P.GREEN, P.ORANGE, P.PURPLE, P.CYAN]
    for k, name in enumerate(cues):
        ax.plot(eps, Lk[k].mean(1), color=cols[k], lw=1.5, marker="o", ms=3, alpha=0.9,
                label=f"cue {k + 1} ({name}) redrawn alone")
    ax.plot(eps, Lk.sum(0).mean(1), color="#78909C", lw=1.2, ls=":", label="arithmetic sum of the cues alone")
    ax.plot(eps, La.mean(1), color=P.RED, lw=3.4, marker="o", ms=5.5, zorder=5,
            path_effects=[pe.Stroke(linewidth=6, foreground="white"), pe.Normal()],
            label="ALL cues redrawn together = the actual release")
    m = La.mean(1)
    ax.annotate(f"{m[-1]:.2f}", (eps[-1], m[-1]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9,
                color=P.RED, fontweight="bold")
    ax.set_title(f"photo {key}  ·  {len(cues)} sensitive cues", fontsize=10, loc="left", fontweight="bold")
    ax.set_xlim(-0.3, eps[-1] + 0.9)
    ax.set_xticks(range(0, int(eps[-1]) + 1, 2))
    ax.set_ylim(0, None)
    ax.grid(color="#ECEFF1", lw=0.6)
    ax.set_axisbelow(True)
    if legend:
        kw = LEGEND.get(key, dict(loc="best"))
        ax.legend(frameon=False, fontsize=7.6, **kw)


def main(keys, everything=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plotstyle as P
    P.apply_style(paper=True)
    from render_single import photos
    done = [p["key"] for p in photos((2, 3, 4, 5)) if (RUNS / "scores" / f"{p['key']}.npz").exists()]
    if everything:
        for page, i in enumerate(range(0, len(done), 12), 1):
            fig, axs = plt.subplots(3, 4, figsize=(17, 11))
            for ax, key in zip(axs.ravel(), done[i:i + 12]):
                draw(ax, key, P)
            for ax in axs.ravel()[len(done[i:i + 12]):]:
                ax.set_visible(False)
            fig.suptitle(f"mPL of each cue alone and of all cues together, against ε (page {page})", fontsize=12, x=0.01, ha="left")
            fig.supxlabel("ε (nats / 1000 km)")
            fig.supylabel("mPL (nats / 1000 km); line = mean of 4 draws, band = range")
            fig.tight_layout()
            P.save(fig, str(HERE / f"fig_per_photo_all_{page:02d}.png"), dpi=130)
        return
    if not keys:
        n_of = {p["key"]: sum(c["selected"] for c in p["cues"]) for p in photos((2, 3, 4, 5))}
        keys = []
        for want in (2, 2, 3, 3, 4, 5):
            keys.append(next(k for k in done if n_of[k] == want and k not in keys))
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.8))
    for ax, key in zip(axs.ravel(), keys):
        draw(ax, key, P)
    fig.suptitle("Leakage (mPL) of one cue redrawn alone vs. all cues redrawn together, against ε  (red = the actual release)",
                 fontsize=12, x=0.01, ha="left", fontweight="bold")
    fig.supxlabel("ε (nats / 1000 km): larger ε = decoy closer to the true place", y=0.062)
    fig.supylabel("mPL read by the frozen GeoCLIP attacker (nats / 1000 km)")
    note = ("Each curve: mean over the 4 decoy draws per ε (no bands: the spread over draws is shown in fig_stage1_mpl / fig_stage2)."
            + chr(10) + "\"Cue k redrawn alone\": region k redrawn for its decoy, every other sensitive region redrawn with the location-free "
            "reference conditioning (as in R).  mPL is always measured against the same reference R.")
    fig.text(0.01, 0.004, note, fontsize=8.5, color="#546E7A", ha="left", va="bottom", linespacing=1.4)
    fig.tight_layout(rect=(0, 0.085, 1, 1))
    for ext in ("png", "pdf"):
        P.save(fig, str(HERE / f"fig_per_photo.{ext}"), dpi=180)


if __name__ == "__main__":
    a = sys.argv[1:]
    main([x for x in a if x != "--all"], "--all" in a)
