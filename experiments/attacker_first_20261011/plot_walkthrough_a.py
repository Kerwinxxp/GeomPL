"""Report figures for mechanism A: one photo through the whole pipeline, more example photos, mPL against eps.

Range: eps from 0 to 10 (decided by the user on 2026-10-13: on the 10 pilot photos the mean mPL does not change
between eps 10 and eps 50, see ANALYSIS_protect_a.md).
Photos shown: picked on 2026-10-13, after the results, among the 10 pilot photos: those whose redrawn image is easy
to read (the deck's running example 158307292 turns its statue into something unreadable).  The photo walked through
is, among those, one whose own mean mPL lies close to the median curve of the 10 photos and whose surroundings have
many public photos (so that step 2 can be drawn).  The mPL curves use all 10 pilot photos.
Numbers under a release are the photo's value at that eps = mean over its 4 releases, as in protect_a_analyze.py.
Everything is read from files that already exist (cue table, renders and scores, <run folder>_stats.json);
definitions are those of protect_a_render.py and protect_a_analyze.py.
Public photos: the run adopted by the user on 2026-10-13 is loc200 (only the photos GeoCLIP places within 200 km,
corpus_select.py), and it is the default here; its mPL curves use every photo of the cue table that has been run.
--corpus all draws the same figures for the first pilot (all 4368 public photos, 10 photos), with the suffix _allcorpus.

  fig_a_walk_1_cues.png      step 1: the sensitive regions (cues) of the photo
  fig_a_walk_2_noise.png     step 2 as a storyboard for one cue: fake location -> public photos around it -> redraw
  fig_a_walk_3_redraw.png    step 3: the regions redrawn - reference (eps -> 0) and releases
  fig_a_walk_4_examples.png  three more photos: original, reference, releases
  fig_a_walk_5_mpl.png       mean and max mPL against eps (median of the photos)

  python plot_walkthrough_a.py [--corpus all]
Every figure is written as .png (reports) and .pdf (paper: vector text and lines; photos at the .png resolution,
over 300 dpi once the 15-17 inch figures are scaled to the page width), 2026-10-19.
"""
import os
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cue_scale_pilot_20261005"))
import common as C  # noqa: E402

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from belief_elicit import plotstyle as S  # noqa: E402
from cue_table import TABLE, load_table  # noqa: E402
from segment import RUNS, original  # noqa: E402

KEY = "43779838"
MORE = ["181848051", "253013198", "227569033"]
TAU = 1.33
XMAX = 10
SHOW = [1, 5, 10]
EMB = Path(os.environ.get("GEOBAYES_RUNS", "D:/GeoBayes_runs")) / "gps_control_pilot_20261004/emb.npz"
RUN = {"loc200": dict(folder="protect_a_loc200", suffix="", limit_km=200.0, pool="the selected public photos",
                      note="only photos the attacker can place (within 200 km)"),
       "all": dict(folder="protect_a", suffix="_allcorpus", limit_km=None, pool="all public photos", note="any subject")}
CFG = RUN["loc200"]                                                     # set by main()
CORPUS_DIR = HERE.parents[1] / "data/yfcc4k/images"                    # the public photos behind EMB
WHAT = {("43779838", 0): "the sea and the beach"}                        # plain words for a cue, for the figures
CUE_COL = ["#FB8C00", "#D81B60", "#1E88E5", "#43A047", "#8E24AA"]
SHORT = {"buildings and structures": "buildings", "people and animals": "people, animals", "signs and street objects": "signs, street objects",
         "terrain and water": "terrain, water", "ground and roads": "ground, roads", "indoor and objects": "indoor objects"}
RADII = ["1", "3", "10", "30", "100", "300", "1000", "3000"]
MUTED = "#616161"


class Photo:
    def __init__(self, key, folder=None):
        folder = folder or CFG["folder"]
        self.key = key
        self.p = next(q for q in load_table() if q["key"] == key)
        self.img = np.asarray(Image.open(original(key)).convert("RGB"))
        d = np.load(TABLE / "masks" / f"{key}.npz")
        self.lab, self.sel = d["labels"], np.flatnonzero(d["selected"])
        self.cues = [c for c in self.p["cues"] if c["selected"]]
        self.names = [SHORT.get(c["name"], c["name"]) for c in self.cues]
        self.src = RUNS / folder / key
        self.meta = json.loads((self.src / "meta.json").read_text(encoding="utf-8"))
        self.eps = self.meta["eps"]
        z = np.load(RUNS / f"{folder}_scores" / f"{key}.npz")
        self.lp = {f: C.logsoftmax(s / TAU) for f, s in zip(z["files"], z["scores"])}
        D = C.pairwise_km(z["gps"])
        self.ia, self.ib = np.triu_indices(len(D), k=1)
        self.d = D[self.ia, self.ib]
        self.stat = next(r for r in json.loads((HERE / f"{folder}_stats.json").read_text(encoding="utf-8")) if r["key"] == key)

    def rel(self, eps, draw=0):
        return next(n for n, m in self.meta["releases"].items() if m["eps"] == eps and m["draw"] == draw)

    def image(self, name):
        return np.asarray(Image.open(self.src / name).convert("RGB"))

    def mpl(self, eps):
        """-> the photo's mean and max mPL at eps (mean over its releases), nats / 1000 km."""
        i = self.eps.index(eps)
        return self.stat["mpl"][i], self.stat["max"][i]


def show(ax, im, title, fs=10):
    ax.imshow(im)
    ax.set_title(title, fontsize=fs)
    ax.axis("off")


def grid(ax, axis="both"):
    ax.grid(axis=axis, color="#ECEFF1", lw=0.6)
    ax.set_axisbelow(True)


def outline(ax, P, lw=1.6):
    for k, j in enumerate(P.sel):
        ax.contour(P.lab == j, levels=[0.5], colors=[CUE_COL[k]], linewidths=lw)


def save(fig, png, dpi):
    """The report .png and, next to it, the .pdf the paper uses."""
    S.save(fig, png, dpi=dpi)
    S.save(fig, png[:-4] + ".pdf", dpi=dpi)


def fig_cues(P):
    wide = P.img.shape[1] > P.img.shape[0]
    fig, axs = plt.subplots(1, 3, figsize=(16.5 if wide else 12.6, 5.2 if wide else 6.3),
                            gridspec_kw=dict(width_ratios=[1.25, 1.25, 1.5] if wide else [0.8, 0.8, 1.55]))
    show(axs[0], P.img, "a  The photo")
    gray = P.img.astype(float).mean(2, keepdims=True).repeat(3, 2) / 255
    over = 0.55 * gray + 0.45
    h, w = P.lab.shape
    for k, j in enumerate(P.sel):
        m = P.lab == j
        over[m] = 0.45 * P.img[m] / 255 + 0.55 * np.array(matplotlib.colors.to_rgb(CUE_COL[k]))
    axs[1].imshow(over)
    for k, j in enumerate(P.sel):
        m = P.lab == j
        comp, n = ndi.label(m)
        big = comp == 1 + np.argmax(ndi.sum(m, comp, range(1, n + 1)))
        yy, xx = np.unravel_index(np.argmax(ndi.distance_transform_edt(big)), big.shape)
        axs[1].text(np.clip(xx, 0.2 * w, 0.8 * w), np.clip(yy, 0.05 * h, 0.95 * h), f"cue {k + 1}", fontsize=9, fontweight="bold",
                    ha="center", va="center", color="white", bbox=dict(boxstyle="round,pad=0.25", fc=CUE_COL[k], ec="white", lw=0.8))
    share = 100 * np.isin(P.lab, P.sel).mean()
    axs[1].set_title(f"b  Sensitive regions = {len(P.sel)} cues ({share:.0f}% of the frame);  gray: left as it is", fontsize=10)
    axs[1].axis("off")

    ax = axs[2]
    cues = P.p["cues"]
    tot = np.array([P.p["photo_evidence_nats"][r] for r in RADII])
    ev = np.array([np.mean([c["evidence_nats"][r] / t for r, t in zip(RADII, tot) if t > 0]) for c in cues]) * 100
    area = np.array([c["area"] for c in cues]) * 100
    y = np.arange(len(cues))[::-1]
    col = {c["index"]: CUE_COL[k] for k, c in enumerate(P.cues)}
    ax.barh(y + 0.19, area, 0.36, color="#CFD8DC", label="share of the photo's area")
    ax.barh(y - 0.19, np.clip(ev, 0, None), 0.36, color=[col.get(c["index"], "#90A4AE") for c in cues],
            label="share of the photo's location evidence (GeoCLIP, Shapley, mean over 8 scales)")
    for yy, c, s_, a in zip(y, cues, ev, area):
        ax.text(max(s_, a, 0) + 1.5, yy, f"above average at {c['scales_passed']} of 8 scales" + ("  → sensitive" if c["selected"] else ""),
                fontsize=8.5, va="center", color=col.get(c["index"], MUTED), fontweight="bold" if c["selected"] else "normal")
    ax.set_yticks(y)
    num = {c["index"]: k + 1 for k, c in enumerate(P.cues)}
    ax.set_yticklabels([(f"cue {num[c['index']]}: " if c["index"] in num else "") + SHORT.get(c["name"], c["name"]) for c in cues], fontsize=9.5)
    for t, c in zip(ax.get_yticklabels(), cues):
        t.set_color(col.get(c["index"], S.INK))
    ax.set_xlim(0, max(ev.max(), area.max()) * 2.0)
    ax.set_xlabel("% of the photo")
    ax.set_title("c  Why these regions: how much each one tells the attacker\nrule: evidence per area above the photo's average at 5 or more of 8 scales",
                 fontsize=9.5, loc="left")
    leg = ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=1)
    leg.legend_handles[1].set_color("#607D8B")
    grid(ax, "x")
    fig.suptitle("Step 1  Which regions are sensitive cues (decided by the attacker's own belief)", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, str(HERE / f"fig_a_walk_1_cues{CFG['suffix']}.png"), dpi=170)


def thumb(path, size=240):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    m = min(w, h)
    return np.asarray(im.crop(((w - m) // 2, (h - m) // 2, (w - m) // 2 + m, (h - m) // 2 + m)).resize((size, size), Image.LANCZOS))


SAMPLE_SEED = {"protect_a": 2, "protect_a_loc200": 4}                 # see fig_noise


def fig_noise(P, k=0, n=6):
    """Storyboard for one cue: fake location -> public photos shot around it -> the cue redrawn, at three eps.
    The photos shown are a random sample of the corpus drawn in proportion to their weight in the redraw; the seed
    is the first one whose sample has no picture unfit for a slide (0: a medical close-up, 1: a pin-up drawing;
    with the selected photos also 2: a photographer's credit line, 3: a campaign sign with a person's name)."""
    z = np.load(EMB)
    corpus, ids = z["gps"], z["ids"]
    if CFG["limit_km"] is not None:
        keep = np.load(RUNS / "corpus_geoclip_error.npz")["err_km"] <= CFG["limit_km"]
        corpus, ids = corpus[keep], ids[keep]
    rng = np.random.default_rng(SAMPLE_SEED[CFG["folder"]])
    what = WHAT.get((P.key, k), P.names[k])
    xkm = 1.15 * max(P.meta["releases"][P.rel(e)]["decoy_km"][k] for e in SHOW)
    fig = plt.figure(figsize=(17, 9.6))
    gs = fig.add_gridspec(len(SHOW), 4, width_ratios=[1.3, 1.25, 3.3, 1.3], left=0.015, right=0.985, top=0.80, bottom=0.07,
                          wspace=0.16, hspace=0.42)
    ax = fig.add_subplot(gs[:, 0])
    over = P.img.astype(float) / 255
    m = P.lab == P.sel[k]
    over[m] = 0.5 * over[m] + 0.5 * np.array(matplotlib.colors.to_rgb(CUE_COL[k]))
    ax.imshow(over)
    ax.contour(m, levels=[0.5], colors=[CUE_COL[k]], linewidths=1.6)
    ax.axis("off")
    ax.set_anchor("N")
    ax.text(0.5, -0.04, f"cue {k + 1}: {what}\n(coloured area)", transform=ax.transAxes, ha="center", va="top", fontsize=11,
            color=CUE_COL[k], fontweight="bold")
    cells = []
    for i, eps in enumerate(SHOW):
        rel = P.meta["releases"][P.rel(eps)]
        place, km = rel["decoy"][k], rel["decoy_km"][k]
        d = C.haversine_km(np.asarray(place)[None], corpus)
        w = np.exp(-eps / 1000 * d / 2)
        neff = w.sum() ** 2 / (w ** 2).sum()
        pick = rng.choice(len(w), n, replace=False, p=w / w.sum())
        pick = pick[np.argsort(d[pick])]

        ax = fig.add_subplot(gs[i, 1])
        ax.plot([0, xkm], [0, 0], color="#CFD8DC", lw=4, solid_capstyle="round")
        ax.plot([0, km], [0, 0], color=CUE_COL[k], lw=4, solid_capstyle="round")
        ax.plot(0, 0, marker="*", ms=20, color="#FDD835", mec=S.INK, mew=1, ls="none", zorder=5)
        ax.plot(km, 0, marker="X", ms=14, color=CUE_COL[k], mec=S.INK, mew=1, ls="none", zorder=6)
        ax.text(0, -0.3, "true\nlocation", ha="center", va="top", fontsize=9, color=MUTED)
        ax.text(max(km, 0.3 * xkm), 0.28, f"fake location\n{km:,.0f} km away", ha="center", va="bottom", fontsize=11, fontweight="bold",
                color=CUE_COL[k])
        ax.set_xlim(-0.14 * xkm, 1.06 * xkm)
        ax.set_ylim(-1, 1)
        ax.axis("off")
        ax.text(-0.02, 1.12, f"ε = {eps:g}" + ("   strong noise" if i == 0 else "   weak noise" if i == len(SHOW) - 1 else ""),
                transform=ax.transAxes, fontsize=13, fontweight="bold", color=S.INK, va="bottom")

        sub = gs[i, 2].subgridspec(1, n, wspace=0.05)
        ths = []
        for j, idx in enumerate(pick):
            t = fig.add_subplot(sub[0, j])
            t.imshow(thumb(CORPUS_DIR / str(ids[idx])))
            t.axis("off")
            t.set_title(f"{d[idx]:,.0f} km", fontsize=9, color=MUTED, pad=3)
            ths.append(t)
        ths[0].text(0, -0.08, f"{n} of the about {neff:,.0f} photos that count" + chr(10) + "(a photo counts half as much for every "
                    f"{round(2000 * np.log(2) / eps, -1):,.0f} km it is further from the fake location)", transform=ths[0].transAxes,
                    fontsize=9.5, color=MUTED, va="top", linespacing=1.4)

        r = fig.add_subplot(gs[i, 3])
        r.imshow(P.image(P.rel(eps)))
        r.axis("off")
        cells.append((ax, ths, r))
    fig.canvas.draw()
    top = cells[0][0].get_position().y1 + 0.075
    for x, t in ((fig.axes[0].get_position(), "The cue to protect"), (cells[0][0].get_position(), "① Draw a fake location"),
                 (None, "② Take public photos shot around the fake location"), (cells[0][2].get_position(), "③ Redraw the cue to match\ntheir average look")):
        x0, x1 = (x.x0, x.x1) if x is not None else (cells[0][1][0].get_position().x0, cells[0][1][-1].get_position().x1)
        fig.text((x0 + x1) / 2, top, t, ha="center", va="bottom", fontsize=12, fontweight="bold")
    x0, x1 = cells[0][1][0].get_position().x0, cells[0][1][-1].get_position().x1
    fig.text((x0 + x1) / 2, top - 0.006, CFG["note"] + "; a random sample, nearer photos are more likely.  Above each: its distance from the fake location",
             ha="center", va="top", fontsize=9.5, color=MUTED)
    for ax, ths, r in cells:
        y = (ths[0].get_position().y0 + ths[0].get_position().y1) / 2
        for x0, x1 in ((ax.get_position().x1, ths[0].get_position().x0), (ths[-1].get_position().x1, r.get_position().x0)):
            fig.text((x0 + x1) / 2, y, "→", ha="center", va="center", fontsize=22, color="#78909C")
    fig.text(0.015, 0.975, f"Step 2  How the noise on the location becomes a new picture   (shown for cue {k + 1}; every cue goes through the same "
             "steps with its own fake location)", fontsize=13, va="top")
    fig.text(0.015, 0.935, "The fake location is drawn at random around the true location:  P(fake | true) ∝ exp(−ε · distance / 2).   "
             "Small ε: it lands far away and the photos come from a wide area.   Large ε: it lands close and so do the photos.",
             fontsize=10.5, va="top", color=MUTED)
    save(fig, str(HERE / f"fig_a_walk_2_noise{CFG['suffix']}.png"), dpi=150)


def release_note(ax, P, eps):
    m = P.meta["releases"][P.rel(eps)]
    mean, mx = P.mpl(eps)
    ax.text(0.0, -0.03, "decoys of this release:  " + "   ".join(f"cue {k + 1}: {km:,.0f} km away" for k, km in enumerate(m["decoy_km"])),
            transform=ax.transAxes, fontsize=8.5, color=MUTED, va="top")
    ax.text(0.0, -0.11, f"mPL of this photo at ε = {eps:g} (4 releases):  mean {mean:.2f},  max {mx:,.0f}", transform=ax.transAxes, fontsize=9,
            color=S.INK, va="top")


def fig_redraw(P):
    fig, axs = plt.subplots(2, 3, figsize=(15.5, 8.6))
    axs[0, 0].imshow(P.img)
    outline(axs[0, 0], P)
    axs[0, 0].set_title("a  Original, the cues outlined", fontsize=10)
    axs[0, 0].axis("off")
    blank = P.img.copy()
    blank[np.isin(P.lab, P.sel)] = 127
    show(axs[0, 1], blank, "b  Cues removed")
    show(axs[0, 2], P.image("ref.png"), "c  Reference (ε → 0) = the attacker's prior")
    axs[0, 2].text(0.0, -0.03, f"every cue redrawn from {CFG['pool']}, all counted equally", transform=axs[0, 2].transAxes, fontsize=8.5,
                   color=MUTED, va="top")
    for ax, e, t in zip(axs[1], SHOW, "def"):
        show(ax, P.image(P.rel(e)), f"{t}  Release, ε = {e:g}")
        release_note(ax, P, e)
    fig.suptitle("Step 3  Each cue is redrawn (SD 1.5 inpainting, same random seed for reference and releases) as the place its own decoy "
                 "stands for.\nThe frozen attacker reads the reference (prior) and the release (posterior); mPL in nats / 1000 km",
                 fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97), h_pad=2.5)
    save(fig, str(HERE / f"fig_a_walk_3_redraw{CFG['suffix']}.png"), dpi=170)


def fig_examples(keys):
    Ps = [Photo(k) for k in keys]
    fig, axs = plt.subplots(len(Ps), 2 + len(SHOW), figsize=(3.9 * (2 + len(SHOW)), 3.25 * len(Ps)), squeeze=False)
    for a, P in zip(axs, Ps):
        a[0].imshow(P.img)
        outline(a[0], P, lw=1.3)
        a[0].set_title(f"original, {len(P.sel)} cues outlined", fontsize=9.5)
        a[0].axis("off")
        show(a[1], P.image("ref.png"), "reference (ε → 0)", 9.5)
        for ax, e in zip(a[2:], SHOW):
            mean, mx = P.mpl(e)
            show(ax, P.image(P.rel(e)), f"release, ε = {e:g}", 9.5)
            ax.text(0.0, -0.03, f"mPL of this photo at ε = {e:g}: mean {mean:.2f}, max {mx:,.0f}", transform=ax.transAxes, fontsize=8.5,
                    color=S.INK, va="top")
    fig.suptitle("More photos: the cues, the reference and one release at three ε (mPL against the reference, mean over the photo's 4 releases, "
                 "nats / 1000 km)",
                 fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout(h_pad=2.2)
    save(fig, str(HERE / f"fig_a_walk_4_examples{CFG['suffix']}.png"), dpi=160)


def fig_mpl():
    rows = json.loads((HERE / f"{CFG['folder']}_stats.json").read_text(encoding="utf-8"))
    eps = np.array(rows[0]["eps"])
    sel = eps <= XMAX
    x = eps[sel]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, key, title, fmt in ((axs[0], "mpl", "Mean mPL  (average over all pairs of places)", "{:.2f}"),
                                (axs[1], "max", "Max mPL  (the largest pair of places)", "{:.0f}")):
        X = np.array([r[key] for r in rows])[:, sel]
        med, (lo, hi) = np.median(X, 0), np.percentile(X, [25, 75], 0)
        ax.fill_between(x, lo, hi, color=S.RED, alpha=0.13, lw=0, label=f"middle half of the {len(rows)} photos")
        ax.plot(x, med, color=S.RED, lw=2.8, marker="o", ms=6.5, label=f"median of the {len(rows)} photos")
        for e in (0.05, 1, 2, 5, 10):
            i = int(np.flatnonzero(x == e)[0])
            ax.annotate(fmt.format(med[i]), (x[i], med[i]), xytext=(0, -17) if e in (x[0], x[-1]) else (7, -16), textcoords="offset points",
                        ha="center" if e in (x[0], x[-1]) else "left", fontsize=9.5, color=S.INK, fontweight="bold")
        ax.set_xlim(-0.3, XMAX + 0.4)
        ax.set_xticks(range(0, XMAX + 1))
        ax.set_ylim(0, 1.12 * hi.max())
        ax.set_xlabel("ε (nats / 1000 km)", fontsize=11)
        ax.set_ylabel("mPL (nats / 1000 km)", fontsize=11)
        ax.set_title(title, fontsize=11.5, loc="left")
        ax.legend(frameon=False, fontsize=9.5, loc="lower right")
        grid(ax)
    fig.suptitle(f"mPL against ε: one frozen attacker (GeoCLIP), the same model at every ε; {len(rows)} photos", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, str(HERE / f"fig_a_walk_5_mpl{CFG['suffix']}.png"), dpi=180)


def main(variant="loc200"):
    global CFG
    CFG = RUN[variant]
    S.apply_style(paper=True)
    P = Photo(KEY)
    fig_cues(P)
    fig_noise(P)
    fig_redraw(P)
    fig_examples(MORE)
    fig_mpl()


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--corpus") + 1] if "--corpus" in sys.argv else "loc200")
