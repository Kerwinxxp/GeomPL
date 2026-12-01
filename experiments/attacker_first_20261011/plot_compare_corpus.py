"""Report figures: does it matter which public photos the redraw of mechanism A draws from?  (10 pilot photos)

Question (the user's, 2026-10-13): the public photos are of any subject; should only those that show where they were
taken be used?  Rule fixed before the rerun (corpus_select.py): a public photo is kept if GeoCLIP places it within
200 km of its GPS (1482 of 4368).  Two runs of mechanism A that differ only in the public photos:
  all       RUNS/protect_a          all 4368 photos
  selected  RUNS/protect_a_loc200   the 1482 photos kept
Same test photos, same decoys, same seeds, eps 0-10.  Each run's mPL is against its own reference (its release at
eps -> 0), as in protect_a_analyze.py; the numbers are read from protect_a_stats.json and protect_a_loc200_stats.json.

  fig_corpus_1_photos.png   what the rule keeps and what it drops: a random sample of each
  fig_corpus_2_redraw.png   the same release drawn from either set of photos, side by side
  fig_corpus_3_mpl.png      mean and max mPL against eps for either set (median of the 10 photos)

  python plot_compare_corpus.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plot_walkthrough_a as W  # noqa: E402
from plot_walkthrough_a import CORPUS_DIR, EMB, MUTED, RUNS, S, Photo  # noqa: E402

RUN = {"all": "protect_a", "selected": "protect_a_loc200"}
COL = {"all": "#78909C", "selected": S.RED}
PHOTOS = [W.KEY] + W.MORE
SHOW = [1, 10]
XMAX = 10
SAMPLE_SEED = 2


def fig_photos(n=8):
    """A random sample of the public photos the rule keeps and of those it drops.  SAMPLE_SEED is the first seed whose
    sample carries no name (0: a photographer's watermark, 1: a caption strip under a photo)."""
    z, sel = np.load(EMB), np.load(RUNS / "corpus_geoclip_error.npz")
    ids, err = z["ids"], sel["err_km"]
    rng = np.random.default_rng(SAMPLE_SEED)
    keep = err <= 200
    fig, axs = plt.subplots(2, n, figsize=(2.0 * n, 5.4))
    for a, m, t, c in ((axs[0], keep, f"Kept: GeoCLIP places the photo within 200 km of where it was taken  ({int(keep.sum()):,} photos)", S.RED),
                       (axs[1], ~keep, f"Dropped: GeoCLIP places it further away  ({int((~keep).sum()):,} photos)", MUTED)):
        pick = rng.choice(np.flatnonzero(m), n, replace=False)
        for ax, i in zip(a, pick[np.argsort(err[pick])]):
            ax.imshow(W.thumb(CORPUS_DIR / str(ids[i])))
            ax.axis("off")
            ax.set_title(f"off by {err[i]:,.0f} km", fontsize=9, color=MUTED, pad=3)
        a[0].text(0, 1.2, t, transform=a[0].transAxes, fontsize=11.5, fontweight="bold", color=c, va="bottom")
    fig.suptitle(f"Which public photos show where they were taken?  Rule: the attacker (GeoCLIP) can place them.  A random sample of {n} from each side",
                 fontsize=12, x=0.01, ha="left")
    fig.subplots_adjust(left=0.012, right=0.988, top=0.80, bottom=0.02, hspace=0.5, wspace=0.06)
    S.save(fig, str(HERE / "fig_corpus_1_photos.png"), dpi=160)


def fig_redraw(keys):
    """Per photo: original, then for each eps the first release drawn from all photos and from the selected ones."""
    P = {v: [Photo(k, f) for k in keys] for v, f in RUN.items()}
    cols = [(e, v) for e in SHOW for v in RUN]
    fig, axs = plt.subplots(len(keys), 1 + len(cols), figsize=(3.7 * (1 + len(cols)), 3.2 * len(keys)), squeeze=False)
    for r, a in enumerate(axs):
        p0 = P["all"][r]
        a[0].imshow(p0.img)
        W.outline(a[0], p0, lw=1.3)
        a[0].set_title(f"original, {len(p0.sel)} cues outlined", fontsize=9.5)
        a[0].axis("off")
        for ax, (e, v) in zip(a[1:], cols):
            p = P[v][r]
            W.show(ax, p.image(p.rel(e)), f"ε = {e:g},  {'all' if v == 'all' else 'selected'} public photos", 9.5)
            ax.title.set_color(COL[v] if v == "selected" else S.INK)
            mean, mx = p.mpl(e)
            ax.text(0.0, -0.03, f"mPL of this photo at ε = {e:g}: mean {mean:.2f}, max {mx:,.0f}", transform=ax.transAxes, fontsize=8.5,
                    color=S.INK, va="top")
    fig.suptitle("The same release (same fake locations, same random seed) drawn from all public photos and from the selected ones.  "
                 "mPL against each run's own reference, mean over the photo's 4 releases, nats / 1000 km", fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout(h_pad=2.2)
    S.save(fig, str(HERE / "fig_corpus_2_redraw.png"), dpi=150)


def fig_mpl():
    rows = {v: json.loads((HERE / f"{f}_stats.json").read_text(encoding="utf-8")) for v, f in RUN.items()}
    assert [r["key"] for r in rows["all"]] == [r["key"] for r in rows["selected"]]
    n = len(rows["all"])
    label = {"all": "all 4,368 public photos", "selected": "1,482 photos GeoCLIP can place (within 200 km)"}
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 5.0))
    for ax, key, title, fmt in ((axs[0], "mpl", "Mean mPL  (average over all pairs of places)", "{:.2f}"),
                                (axs[1], "max", "Max mPL  (the largest pair of places)", "{:.0f}")):
        x = np.array([e for e in rows["all"][0]["eps"] if e <= XMAX])
        assert all(r["eps"][:len(x)] == list(x) for v in RUN for r in rows[v])
        med = {v: np.median(np.array([r[key][:len(x)] for r in rows[v]]), 0) for v in RUN}
        for v, other in (("all", "selected"), ("selected", "all")):
            ax.plot(x, med[v], color=COL[v], lw=2.8 if v == "selected" else 2.2, marker="o", ms=6, label=label[v])
            for e in (1, 5, 10):
                i = int(np.flatnonzero(x == e)[0])
                up = med[v][i] >= med[other][i]                           # the higher line is labelled above, the lower one below
                ax.annotate(fmt.format(med[v][i]), (x[i], med[v][i]), xytext=(0, 9) if up else (9, -15) if e < XMAX else (0, -17),
                            textcoords="offset points", ha="center" if up or e == XMAX else "left", fontsize=9.5, color=COL[v],
                            fontweight="bold")
        top = max(m.max() for m in med.values())
        ax.set_xlim(-0.3, XMAX + 0.4)
        ax.set_xticks(range(0, XMAX + 1))
        ax.set_ylim(0, 1.25 * top)
        ax.set_xlabel("ε (nats / 1000 km)", fontsize=11)
        ax.set_ylabel("mPL (nats / 1000 km), median of the photos", fontsize=11)
        ax.set_title(title, fontsize=11.5, loc="left")
        W.grid(ax)
    axs[0].legend(frameon=False, fontsize=10, loc="lower right", title="public photos the redraw draws from", title_fontsize=9.5)
    fig.suptitle(f"mPL against ε with either set of public photos: same {n} photos, same fake locations, one frozen attacker (GeoCLIP)",
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    S.save(fig, str(HERE / "fig_corpus_3_mpl.png"), dpi=180)


def main():
    S.apply_style(paper=True)
    fig_photos()
    fig_redraw(PHOTOS)
    fig_mpl()


if __name__ == "__main__":
    main()
