"""Summary table of every utility measure, drawn as a figure for the report (asked by the user on 2026-10-20).

No new measurement.  Values: eps 0.05 and eps 10 and delta = mean over photos of (eps 10 - eps 0.05) [95% bootstrap
interval] from plot_all_utility.py (each measure summarised as its own analysis does); gray-out and JPEG 90 from
analyze_references.py.  The two sources are checked to agree on the eps 0.05 and eps 10 values.

  <uv python 3.12> plot_utility_table.py   -> fig_utility_table.png / .pdf
"""
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
import analyze_references as AR  # noqa: E402  (activates streetclip)
import plot_all_utility as PA  # noqa: E402

import numpy as np  # noqa: E402

GROUPS = [
    ("Location utility: what the release still reveals about where the photo was taken (the quantity ε trades)", [
        ("Decoy distance (km)", "How far the place the release stands for is from the true place",
         "Distance between the true place and the decoy place each sensitive region is redrawn for, mean over "
         "regions; set by the mechanism, not read from the image", None, 0),
        ("Country geotag (%)", "Whether the photo still gets the right country tag",
         "GeoCLIP top-1 over its 100K GPS gallery; share predicted within 750 km of the true location", "geo_750", 1),
        ("Continent geotag (%)", "Whether the photo still gets the right continent tag",
         "Same, within 2,500 km", "geo_2500", 1)]),
    ("Content similarity: how close the release is to the original (the cost of redrawing)", [
        ("CLIP similarity, whole frame", "Semantic similarity of the whole image",
         "Cosine similarity of CLIP ViT-H/14 image embeddings (1 = identical)", "clip_whole", 3),
        ("CLIP similarity, redrawn regions", "Semantic similarity of the redrawn part only",
         "Same, on the redrawn regions with all other pixels set to gray", "clip_regions", 3),
        ("PSNR, whole frame (dB)", "Pixel fidelity (higher = closer)",
         "From the per-pixel mean squared error at full resolution", "psnr_whole", 2),
        ("PSNR, redrawn regions (dB)", "Pixel fidelity of the redrawn pixels",
         "Mean squared error over the redrawn pixels only", "psnr_regions", 2),
        ("LPIPS, whole frame", "Perceptual difference (lower = closer)",
         "LPIPS (AlexNet), both images resized to a long side of 512", "lpips_whole", 3),
        ("LPIPS, redrawn regions", "Perceptual difference of the redrawn part (lower = closer)",
         "The same LPIPS map averaged over the redrawn pixels", "lpips_regions", 3),
        ("Caption BERTScore F1", "Whether a description of the photo keeps its meaning",
         "Qwen2-VL-7B describes each image in two sentences; BERTScore (roberta-large) between the descriptions",
         "bertscore_f1", 3),
        ("Caption ROUGE-L F1", "Word overlap of the two descriptions",
         "Longest common word subsequence of the two descriptions", "rougeL_f1", 3)]),
    ("Downstream tasks: same answer as on the original (agreement, %)", [
        ("Scene, top-1 label", "Scene classification (album sorting, search)",
         "CLIP ViT-L/14 zero-shot over the 365 Places365 categories; same top-1 label", "scene_top1", 1),
        ("Scene, top-5 overlap", "Scene classification, tolerant to near-synonym labels",
         "Share of the original's top-5 labels among the release's top-5", "scene_top5", 1),
        ("Scene, indoor / outdoor", "Indoor or outdoor",
         "Probabilities of the Places365 indoor categories summed; same side of 0.5", "scene_io", 1),
        ("Objects outside redrawn regions", "Whether objects in the untouched part are still found in place",
         "Grounding DINO, 80 COCO categories; box F1 (same category, IoU >= 0.5) over boxes mostly outside the "
         "redrawn pixels (80 photos have such boxes)", "obj_outside", 1),
        ("Objects inside redrawn regions", "Whether the objects of the redrawn regions are still there",
         "Same, over boxes mostly inside the redrawn pixels", "obj_inside", 1),
        ("Object categories in frame", "Which kinds of objects the photo contains",
         "F1 between the sets of detected categories (position ignored)", "obj_classes", 1),
        ("People count", "How many people are detected",
         "Person boxes counted, bins 0 / 1 / 2 / 3-5 / 6+; same bin", "people", 1)]),
    ("Attribute questions: same answer as on the original (agreement, %); Qwen2-VL-7B answers six multiple-choice "
     "questions", [
        ("Indoor or outdoor", "Is the photo taken indoors or outdoors?", "indoors / outdoors",
         "attr_indoor_outdoor", 1),
        ("Time of day", "What time of day is it?", "day / night / dawn or dusk / unclear", "attr_time_of_day", 1),
        ("Weather", "What is the weather?", "sunny / cloudy / rainy / snowy / foggy / unclear", "attr_weather", 1),
        ("Season", "What season is it?", "spring / summer / autumn / winter / unclear", "attr_season", 1),
        ("How many people", "How many people are visible?", "0 / 1 / 2 / 3-5 / 6 or more", "attr_people", 1),
        ("Main subject", "What is the main subject of the photo?",
         "landscape / city or street / building / people / animal / vehicle / food / object / interior / event",
         "attr_subject", 1),
        ("Mean of the six questions", "Agreement averaged over the six questions", "", "attr_mean", 1)]),
]
HEAD = ["Metric", "What it measures", "How it is measured", "ε = 0.05", "ε = 10", "Δ (ε 10 − ε 0.05)", "Gray-out",
        "JPEG 90"]
WIDTH = [2.05, 2.55, 3.75, 0.72, 0.72, 1.55, 0.72, 0.72]          # inches
WRAP = [27, 34, 52, 0, 0, 0, 0, 0]                                 # characters per line (text columns)
FOOT = ("200 protected photos, 4 releases per ε (averaged per photo).  Agreement: the task model's answer on the "
        "original photo is the reference (no human labels), so it measures whether the answer survives the release, "
        "not whether it is correct.  Location, task and attribute rows: mean over photos; decoy distance and content "
        "rows: median over photos.  Δ: mean over photos of the per-photo difference ε 10 − ε 0.05, [95% bootstrap "
        "interval]; bold = the interval excludes 0.  Gray-out: the pixels the mechanism redraws set to gray (the "
        "sensitive regions removed instead of redrawn).  JPEG 90: the original recompressed at quality 90 (the photo "
        "essentially unchanged).")


def values():
    sections, _ = PA.panels()
    pa = [p for _, items in sections for _, p, _ in items]
    S = AR.summarise(AR.load()[0])
    rows = [r for _, rs in GROUPS for r in rs]
    assert len(pa) == len(rows)
    out = []
    for (_, _, _, key, dec), p in zip(rows, pa):
        ref = (None, None)
        if key is not None:
            s = S[key]
            assert np.isclose(s["mid"][2], p["mid"][0]) and np.isclose(s["mid"][4], p["mid"][-1]), key
            ref = (s["mid"][0], s["mid"][5])
        f = lambda v, sign="": "—" if v is None else f"{v:{sign},.{dec}f}"
        d, lo, hi = p["d"]
        out.append(([f(p["mid"][0]), f(p["mid"][-1]), f"{f(d, '+')} [{f(lo, '+')}, {f(hi, '+')}]", f(ref[0]),
                     f(ref[1])], p["moves"]))
    return out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plotstyle as P
    P.apply_style(paper=True)
    colors = [P.BLUE, P.ORANGE, P.GREEN, P.PURPLE]
    vals = iter(values())
    LINE, PAD, FS, M = 0.155, 0.07, 8.3, 0.25
    x = np.concatenate([[M], M + np.cumsum(WIDTH)])
    W = x[-1] + M

    # layout pass: (kind, y, height, payload)
    items, y = [], M
    items.append(("head", y, LINE + 2 * PAD))
    y += LINE + 2 * PAD
    for g, (title, rows) in enumerate(GROUPS):
        items.append(("group", y, LINE * 1.25 + 2 * PAD, (title, colors[g])))
        y += LINE * 1.25 + 2 * PAD
        for i, (name, what, how, _, _) in enumerate(rows):
            how = f"Options: {how}" if g == 3 and how else how
            cells = [textwrap.wrap(t, w) or [""] for t, w in zip((name, what, how), WRAP[:3])]
            v, moves = next(vals)
            h = max(len(c) for c in cells) * LINE + 2 * PAD
            items.append(("row", y, h, (cells, v, moves, i % 2)))
            y += h
    foot = textwrap.wrap(FOOT, 185)
    H = y + 0.12 + len(foot) * LINE + M

    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    for kind, y0, h, *pl in items:
        if kind == "head":
            ax.add_patch(plt.Rectangle((x[0], y0), x[-1] - x[0], h, color="#263238", lw=0))
            for j, t in enumerate(HEAD):
                ax.text(x[j] + 0.06 if j < 3 else (x[j] + x[j + 1]) / 2, y0 + h / 2, t, ha="left" if j < 3 else "center",
                        va="center", fontsize=FS + 0.4, color="white", fontweight="bold")
        elif kind == "group":
            title, col = pl[0]
            ax.add_patch(plt.Rectangle((x[0], y0), x[-1] - x[0], h, color=col, alpha=0.14, lw=0))
            ax.text(x[0] + 0.06, y0 + h / 2, title, ha="left", va="center", fontsize=FS + 1, color=col,
                    fontweight="bold")
        else:
            cells, v, moves, odd = pl[0]
            if odd:
                ax.add_patch(plt.Rectangle((x[0], y0), x[-1] - x[0], h, color="#F5F7F8", lw=0))
            for j, lines in enumerate(cells):
                ax.text(x[j] + 0.06, y0 + PAD, "\n".join(lines), ha="left", va="top", fontsize=FS,
                        color=P.INK, fontweight="bold" if j == 0 else "normal", linespacing=1.25)
            for j, t in enumerate(v):
                ax.text((x[3 + j] + x[4 + j]) / 2, y0 + PAD, t, ha="center", va="top", fontsize=FS,
                        color=P.INK, fontweight="bold" if (j == 2 and moves) else "normal")
            ax.plot([x[0], x[-1]], [y0 + h, y0 + h], color="#CFD8DC", lw=0.5)
    ax.plot([x[0], x[-1]], [y, y], color="#263238", lw=1.0)
    ax.text(x[0], y + 0.12, "\n".join(foot), ha="left", va="top", fontsize=FS - 0.6, color="#455A64",
            linespacing=1.3)
    for ext in ("png", "pdf"):
        P.save(fig, str(HERE / f"fig_utility_table.{ext}"), dpi=220)


if __name__ == "__main__":
    main()
