"""Overview figure of every utility measure of the mechanism-A releases (loc200, 200 photos) against eps.

Asked by the user on 2026-10-19 ("visualise all the utility").  No new measurement: each panel is drawn from the
stats file of its own analysis and summarised as that analysis reports it, so the numbers match its table.
  location   decoy distance (protect_a_geo_utility.py): median, quartile band
             country / continent geotagging (protect_a_coarse_utility.py): mean, 95% bootstrap band (seed 0)
  content    CLIP similarity (protect_a_utility.py), PSNR / LPIPS (protect_a_content_cost.py), caption BERTScore /
             ROUGE-L (protect_a_captions.py): median, quartile band
  tasks      scene / objects / attributes agreement (tasks.py, analyze_tasks.py): mean, 95% bootstrap band (seed 0)
R (release at eps -> 0) as an open marker left of the eps axis, where the analysis has it.  No line for the original
photo (user, 2026-10-20: the figure is about the trend of each curve); the y range follows the curve, band and R.
Line under each panel title: the plotted value at eps 0.05 and at eps 10, and delta = mean over photos of (value at
eps 10 - value at eps 0.05) with its 95% bootstrap interval; red iff the interval excludes 0 (the rule of analyze_tasks.py;
for the location and content measures applied here for the figure only).  The size of delta is printed because with
200 photos a negligible shift (e.g. 0.05 dB of PSNR) already excludes 0.

  <uv python 3.12> plot_all_utility.py   -> fig_all_utility.png / .pdf
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
import common as C  # noqa: E402

C.activate("streetclip")                     # numpy, matplotlib

import numpy as np  # noqa: E402

RESAMPLES, SEED = 2000, 0
R_X = -1.0


def stats(name):
    return json.loads((repo_paths.ROOT / f"4_utility/protect_a_loc200_{name}_stats.json").read_text(encoding="utf-8"))


def boot_idx(n):
    return np.random.default_rng(SEED).integers(0, n, (RESAMPLES, n))


def change(X):
    """X: photos x eps.  -> (mean of eps10 - eps0.05, its 95% bootstrap interval), whether that excludes 0."""
    d = X[:, -1] - X[:, 0]
    ok = np.isfinite(d)
    d = d[ok]
    b = d[boot_idx(len(d))].mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return (d.mean(), lo, hi), (lo > 0 or hi < 0)


def median_panel(X, ref=None, scale=1.0):
    X = np.asarray(X, float) * scale
    p = dict(mid=np.median(X, 0), lo=np.percentile(X, 25, 0), hi=np.percentile(X, 75, 0), band="median, quartiles")
    p["ref"] = None if ref is None else float(np.median(np.asarray(ref, float) * scale))
    p["d"], p["moves"] = change(X)
    return p


def mean_panel(X, ref=None, scale=100.0):
    X = np.asarray(X, float) * scale
    b = np.nanmean(X[boot_idx(len(X))], 1)
    p = dict(mid=np.nanmean(X, 0), lo=np.nanpercentile(b, 2.5, 0), hi=np.nanpercentile(b, 97.5, 0),
             band="mean, 95% bootstrap")
    p["ref"] = None if ref is None else float(np.nanmean(np.asarray(ref, float) * scale))
    p["d"], p["moves"] = change(X)
    return p


def panels():
    sections = []
    geo, coarse = stats("geo_utility"), stats("coarse")
    loc = [("decoy distance (km, lower = closer)", median_panel([r["loss_km"] for r in geo]), dict(orig=None))]
    for t, name in ((750, "country"), (2500, "continent")):
        X = [[np.mean(np.array(x) <= t) for x in r["releases"]] for r in coarse]
        p = mean_panel(X, [r["ref"] <= t for r in coarse])
        loc.append((f"{name} geotag: within {t:,} km (%)", p,
                    dict(orig=100 * np.mean([r["original"] <= t for r in coarse]))))
    sections.append(("Location utility (depends on where the photo is from)", loc))

    ut, ct = stats("utility"), stats("content")
    content = [("CLIP similarity, whole frame", median_panel([r["whole"] for r in ut], [r["whole_ref"] for r in ut])),
               ("CLIP similarity, redrawn regions",
                median_panel([r["regions"] for r in ut], [r["regions_ref"] for r in ut]))]
    for k, name in (("psnr_whole", "PSNR, whole frame (dB)"), ("psnr_regions", "PSNR, redrawn regions (dB)"),
                    ("lpips_whole", "LPIPS, whole frame (lower = closer)"),
                    ("lpips_regions", "LPIPS, redrawn regions (lower = closer)"),
                    ("bertscore_f1", "caption BERTScore F1"), ("rougeL_f1", "caption ROUGE-L F1")):
        content.append((name, median_panel([r[k] for r in ct], [r[f"{k}_ref"] for r in ct])))
    sections.append(("Content similarity to the original (1 / 0 / infinity = the original itself)",
                     [(a, b, dict(orig=None)) for a, b in content]))

    rows = json.loads((HERE / "utility_tasks_stats.json").read_text(encoding="utf-8"))

    def task(m):
        X = np.array([r["cells"][m] for r in rows], float)
        return mean_panel(X[:, 1:], X[:, 0])
    tasks = [("scene: top-1 Places365 label", "scene_top1"), ("scene: top-5 overlap", "scene_top5"),
             ("scene: indoor / outdoor", "scene_io"), ("objects outside redrawn regions (box F1)", "obj_outside"),
             ("objects inside redrawn regions (box F1)", "obj_inside"), ("object categories in frame (F1)", "obj_classes"),
             ("people count bin (detector)", "people")]
    sections.append(("Downstream tasks: same answer as on the original (%)",
                     [(a, task(m), dict(orig=100)) for a, m in tasks]))
    attrs = [("indoor or outdoor", "attr_indoor_outdoor"), ("time of day", "attr_time_of_day"),
             ("weather", "attr_weather"), ("season", "attr_season"), ("how many people", "attr_people"),
             ("main subject", "attr_subject"), ("mean of the 6 questions", "attr_mean")]
    sections.append(("Attribute questions (Qwen2-VL): same answer as on the original (%)",
                     [(a, task(m), dict(orig=100)) for a, m in attrs]))
    return sections, rows[0]["eps"]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plotstyle as P
    P.apply_style(paper=True)
    sections, eps = panels()
    x = np.array(eps, float)
    colors = [P.BLUE, P.ORANGE, P.GREEN, P.PURPLE]
    ncol = 4
    nrows = [int(np.ceil(len(s[1]) / ncol)) for s in sections]
    ROW, HEAD = 3.3, 0.9                        # inches per panel row, per section header
    heights = [n * ROW + HEAD for n in nrows]
    fig = plt.figure(figsize=(15, sum(heights) + 0.4))
    subs = fig.subfigures(len(sections), 1, height_ratios=heights)
    for sf, (title, items), nr, col, h in zip(subs, sections, nrows, colors, heights):
        sf.suptitle(title, x=0.01, y=1 - 0.12 / h, ha="left", va="top", fontsize=13, fontweight="bold", color=col)
        axs = sf.subplots(nr, ncol, squeeze=False,
                          gridspec_kw=dict(top=1 - HEAD / h, bottom=0.42 / h, left=0.05, right=0.985,
                                           hspace=0.95 / (ROW - 0.95), wspace=0.3)).ravel()
        for ax in axs[len(items):]:
            ax.set_visible(False)
        for ax, (name, p, extra) in zip(axs, items):
            ax.fill_between(x, p["lo"], p["hi"], color=col, alpha=0.15, lw=0)
            ax.plot(x, p["mid"], color=col, lw=2.2, marker="o", ms=3.5)
            if p["ref"] is not None:
                ax.plot([R_X], [p["ref"]], ls="none", marker="o", ms=6.5, mfc="white", mec=col, mew=1.6)
            lo = min(np.nanmin(p["lo"]), p["ref"] if p["ref"] is not None else np.inf)
            hi = max(np.nanmax(p["hi"]), p["ref"] if p["ref"] is not None else -np.inf)
            pad = 0.12 * (hi - lo if hi > lo else 1)
            ax.set_ylim(lo - pad, hi + 1.6 * pad)
            ax.set_xlim(R_X - 0.6, x[-1] + 0.5)
            ax.set_xticks([R_X, 0, 2, 4, 6, 8, 10])
            ax.set_xticklabels(["R", "0", "2", "4", "6", "8", "10"], fontsize=8.5)
            ax.tick_params(axis="y", labelsize=8.5)
            ax.grid(color="#ECEFF1", lw=0.6)
            ax.set_axisbelow(True)
            ax.set_title(name, fontsize=10, loc="left", pad=15)
            dec = 0 if abs(p["mid"][0]) >= 100 else 1 if abs(p["mid"][0]) >= 3 else 3
            fmt = lambda v, sign="": f"{v:{sign},.{dec}f}"
            d, dlo, dhi = p["d"]
            ax.text(0, 1.015, f"0.05→10: {fmt(p['mid'][0])}→{fmt(p['mid'][-1])}   "
                    f"Δ {fmt(d, '+')} [{fmt(dlo, '+')}, {fmt(dhi, '+')}]",
                    transform=ax.transAxes, fontsize=8.2, va="bottom",
                    color=P.RED if p["moves"] else "#78909C", fontweight="bold" if p["moves"] else "normal")
            ax.text(1, 0.02, p["band"], transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="#90A4AE")
    fig.text(0.01, 0.0, "x axis: ε (nats / 1000 km); R = reference release at ε → 0 (open marker).  Δ: mean over photos "
             "of (ε 10 − ε 0.05) [95% bootstrap interval]; red = interval excludes 0.  200 photos, 4 releases per ε.",
             fontsize=9, color="#546E7A", ha="left", va="bottom")
    for ext in ("png", "pdf"):
        P.save(fig, str(HERE / f"fig_all_utility.{ext}"), dpi=150)


if __name__ == "__main__":
    main()
