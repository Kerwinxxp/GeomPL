"""Schematic of the idea: one distance for the mechanism and for mPL.

Top row: original image (sensitive region outlined) -> true city L -> exponential mechanism -> fake city L'
-> released image (region re-rendered at L'). Bottom row: mechanism-aware attacker -> mPL -> the measured curve
(real GeoRanker median from results/main_georanker.json). An orange band ties the distance d in the mechanism
to the d in mPL. Output: results/fig_idea_zh.png, results/fig_idea_en.png
Run: python experiments/mpl_eps_expmech/viz_idea.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runtime import ROOT, RUNS  # noqa: E402

sys.path.insert(0, str(ROOT))
import data  # noqa: E402
import scores  # noqa: E402
from scores import release_path  # noqa: E402

RESULTS = HERE / "results"
NAVY, BLUE, ORANGE, INK, MUTED, GRID, PAPER = "#14213D", "#2A78D6", "#EB6834", "#1F1F1E", "#6B6A64", "#E3E1D9", "#FBFBF8"
T = {
    "zh": dict(
        title="思路：把噪声加在位置上，让机制和 mPL 使用同一个距离 d",
        orig="原图（红框：敏感线索区域）", L="真实城市 L", Lv="巴黎", mech="指数机制",
        mech_f="P(L′ = c′ | L) ∝ exp( −ε · d(L, c′) / 2 )", mech_s="在 137 个候选城市上采样",
        Lp="假城市 L′", Lpv="Seraing（距 L 301 km）", rel="发布图：区域按 L′ 重画，其余不变",
        render="重画（SD1.5）\n只看 L′ 与区域外画面", att="攻击者（知道机制）",
        att_f="P(L = a | 图) ∝ 先验(a) · Σ W_ε(c″ | a) · 似然(图像 c″)", mpl="泄露指标 mPL",
        mpl_f="mPL(a, b) = | Δ log 几率(a : b) | / d(a, b)", curve="实测：mPL 随 ε 上升，恒 ≤ ε",
        band="同一个距离 d = 城市之间的地理距离（千公里）   →   ε 与 mPL 的单位都是 nats / 1000 km，可以直接比较",
        xl="ε (nats / 1000 km)", bound="上界 mPL = ε", med="GeoRanker 中位数"),
    "en": dict(
        title="Idea: add the noise to the location, so the mechanism and mPL share one distance d",
        orig="original (red: sensitive cue region)", L="true city L", Lv="Paris", mech="exponential mechanism",
        mech_f="P(L′ = c′ | L) ∝ exp( −ε · d(L, c′) / 2 )", mech_s="sampled over the 137 candidate cities",
        Lp="fake city L′", Lpv="Seraing (301 km from L)", rel="release: region re-rendered at L′, rest unchanged",
        render="re-render (SD1.5)\nsees only L′ and the exterior", att="attacker (knows the mechanism)",
        att_f="P(L = a | image) ∝ prior(a) · Σ W_ε(c″ | a) · likelihood(looks like c″)", mpl="leakage metric mPL",
        mpl_f="mPL(a, b) = | Δ log-odds(a : b) | / d(a, b)", curve="measured: mPL rises with ε, always ≤ ε",
        band="one distance d = geographic distance between cities (1000 km)   →   ε and mPL are both in nats / 1000 km",
        xl="ε (nats / 1000 km)", bound="bound mPL = ε", med="GeoRanker median"),
}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    from PIL import Image
    from viz_c import outline, region_of

    fp = lambda size, bold=False: FontProperties(  # noqa: E731
        fname="C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc", size=size)
    g = data.geometry()
    jobs, table = scores.load("c1", "selected")
    recs = {r["image_id"]: r for r in data.load_images()}
    item = next(it for it in jobs["images"] if "Paris" in it["gt_label"])
    rec = recs[item["image_id"]]
    region, _ = region_of(rec, item)
    orig = outline(np.asarray(data.load_image(rec)), region, width=5)
    c = next(i for i, n in enumerate(g["clusters"]) if n.startswith("Seraing"))
    rel = np.asarray(Image.open(release_path(RUNS / "c1" / "selected", item["image_id"], c, 0)))
    main_ = json.loads((RESULTS / "main_georanker.json").read_text(encoding="utf-8"))["summary"]

    for lang, t in T.items():
        fig = plt.figure(figsize=(16, 7.4), facecolor=PAPER)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 16)
        ax.set_ylim(0, 7.4)
        ax.axis("off")
        ax.text(0.45, 6.95, t["title"], fontproperties=fp(19, True), color=NAVY, va="center")

        def box(x, y, w, h, head, body, sub=None, fc="#FFFFFF", ec=GRID, hc=BLUE, bc=INK, bsize=13):
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.14", fc=fc, ec=ec, lw=1.2))
            ax.text(x + 0.22, y + h - 0.32, head, fontproperties=fp(11.5, True), color=hc, va="center")
            ax.text(x + 0.22, y + h / 2 - (0.05 if sub is None else -0.05), body, fontproperties=fp(bsize, True),
                    color=bc, va="center")
            if sub:
                ax.text(x + 0.22, y + 0.3, sub, fontproperties=fp(10.5), color=MUTED if fc == "#FFFFFF" else "#C9D6E8",
                        va="center")

        def arrow(x0, y0, x1, y1, color=BLUE, rad=0.0):
            ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=20, lw=2.2, color=color,
                                         connectionstyle=f"arc3,rad={rad}"))

        def thumb(x, y, w, h, img, label):
            a = fig.add_axes([x / 16, y / 7.4, w / 16, h / 7.4])
            a.imshow(img)
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_color(GRID)
            ax.text(x + w / 2, y - 0.22, label, fontproperties=fp(10.5), color=MUTED, ha="center", va="center")

        # top row
        yt, ht = 3.95, 2.45
        thumb(0.45, yt, 1.8, ht, orig, t["orig"])
        arrow(2.4, yt + ht / 2, 3.0, yt + ht / 2)
        box(3.05, yt + 0.6, 2.0, 1.25, t["L"], t["Lv"], bsize=16)
        arrow(5.15, yt + ht / 2, 5.75, yt + ht / 2)
        box(5.8, yt + 0.35, 4.55, 1.75, t["mech"], t["mech_f"], t["mech_s"], fc=NAVY, ec=NAVY, hc="#8FB8EE",
            bc="#FBFBF8", bsize=14)
        arrow(10.45, yt + ht / 2, 11.05, yt + ht / 2)
        box(11.1, yt + 0.6, 2.35, 1.25, t["Lp"], t["Lpv"], bsize=13)
        arrow(13.55, yt + ht / 2, 14.15, yt + ht / 2)
        ax.text(12.27, yt + 0.25, t["render"], fontproperties=fp(9.5), color=MUTED, ha="center", va="center")
        thumb(14.2, yt, 1.8 * 0.92, ht, rel, "")
        ax.text(14.2 + 0.83, yt - 0.22, t["rel"], fontproperties=fp(10.5), color=MUTED, ha="right", va="center")

        # bottom row
        yb = 1.25
        ax.plot([15.03, 15.03], [yt - 0.45, yb + 0.8], color=BLUE, lw=2.2, solid_capstyle="round")   # elbow
        arrow(15.03, yb + 0.8, 13.95, yb + 0.8)
        box(8.3, yb, 5.55, 1.6, t["att"], t["att_f"], bsize=11.5)
        arrow(8.2, yb + 0.8, 7.6, yb + 0.8)
        box(3.75, yb, 3.8, 1.6, t["mpl"], t["mpl_f"], bsize=12.5)
        arrow(3.65, yb + 0.8, 3.05, yb + 0.8)
        a = fig.add_axes([0.62 / 16, (yb + 0.18) / 7.4, 2.25 / 16, 1.5 / 7.4], facecolor="#FFFFFF")
        eps = np.array(main_["eps"])
        a.plot(eps, eps, color="#9A9890", lw=1.2)
        a.fill_between(eps, main_["aware_mean"]["q25"], main_["aware_mean"]["q75"], color=BLUE, alpha=0.18, lw=0)
        a.plot(eps, main_["aware_mean"]["median"], color=BLUE, lw=2.2)
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_ylim(2e-3, 60)
        a.tick_params(labelsize=7, colors=MUTED, length=2)
        a.set_xlabel(t["xl"], fontproperties=fp(8), color=MUTED, labelpad=1)
        a.set_ylabel("mPL", fontproperties=fp(8), color=MUTED, labelpad=1)
        a.text(0.06, 12, t["bound"], fontproperties=fp(7.5), color=MUTED)
        a.text(1.6, 0.012, t["med"], fontproperties=fp(7.5), color=BLUE)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            a.spines[sp].set_color(GRID)
        ax.text(0.62 + 1.12, yb + 1.95, t["curve"], fontproperties=fp(10.5, True), color=NAVY, ha="center", va="center")

        # the shared distance
        ax.add_patch(FancyBboxPatch((0.45, 0.22), 15.1, 0.62, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc="#FDEDE3", ec=ORANGE, lw=1.4))
        ax.text(8.0, 0.53, t["band"], fontproperties=fp(12.5, True), color="#9A3D12", ha="center", va="center")
        for x0, y0 in ((7.93, yt + 0.35), (7.0, yb)):         # from each formula's d down to the band
            ax.plot([x0, x0], [y0 - 0.03, 0.86], color=ORANGE, lw=1.6, ls=(0, (4, 3)), zorder=0)
            ax.text(x0 + 0.1, y0 - 0.22, "d", fontproperties=fp(12, True), color=ORANGE, va="center")
        fig.savefig(RESULTS / f"fig_idea_{lang}.png", dpi=160, facecolor=PAPER)
        plt.close(fig)
        print(RESULTS / f"fig_idea_{lang}.png")


if __name__ == "__main__":
    main()
