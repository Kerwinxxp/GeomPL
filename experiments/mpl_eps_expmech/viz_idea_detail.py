"""Schematic with the attacker's posterior spelled out term by term (real numbers from one image).

Top: the mechanism (true city -> exponential mechanism -> fake city -> released image).
Middle: the mechanism-aware attacker = Bayes' rule with the fake city summed out. The three terms of the formula
        are colour-matched to three cards that say where each comes from and show real values for the Paris
        image at eps = 5, release drawn at Seraing; a fourth card shows the resulting posterior.
Bottom: the mPL formula (unchanged) with one worked pair, and the measured curve.
The attacker panel also carries the derivation (Bayes' rule -> sum over the hidden fake city -> two facts
guaranteed by the mechanism's design -> the formula).
Output: results/fig_idea_full_en.png, results/fig_idea_full_zh.png
Run: python experiments/mpl_eps_expmech/viz_idea_detail.py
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
import expmech as em  # noqa: E402
import scores  # noqa: E402
from scores import release_path  # noqa: E402

RESULTS = HERE / "results"
RUN = RUNS / "c1" / "selected"
EPS0 = 5.0
NAVY, BLUE, ORANGE, GREEN, INK, MUTED, GRID, PAPER = ("#14213D", "#2A78D6", "#D9531E", "#12855C", "#1F1F1E",
                                                      "#6B6A64", "#E3E1D9", "#FBFBF8")
W_FIG, H_FIG = 16.0, 13.9
SHIFT = 2.1            # extra height of the attacker panel, for the derivation lines

T = {
    "en": dict(
        title="Idea: add the noise to the location, so the mechanism and mPL share one distance d",
        orig="original (red: sensitive cue region)", L="true city L", Lv="Paris", mech="exponential mechanism",
        mech_s="sampled over the 137 candidate cities", Lp="fake city L′", Lpv="Seraing (301 km from L)",
        render="re-render (SD1.5)\nsees only L′ and the exterior", rel="release: region re-rendered at L′, rest unchanged",
        att="Attacker (knows the mechanism):  Bayes' rule,  P(L = a | image) ∝ P(a) · P(image | a),  with the fake city "
            "c″ summed out",
        lhs="P(L = a | image)  ∝", t1="prior(a)", t2="W_ε(c″ | a)", t3="likelihood(image | c″)", sum="Σ over c″",
        c1="① prior(a)", c1s="belief before looking at the\nprotected region\n= scorer's output on the ERASE\nimage (region redrawn with\nno location)",
        c2="② W_ε(c″ | a)", c2s="the mechanism itself: if the truth\nwere a, how likely is the fake\ncity c″?  Known formula, no model.\nrows: truth a;  columns: fake c″",
        c3="③ likelihood(image | c″)", c3s="how much the released region\nlooks like c″\n= scorer's output on the RELEASE\n÷ its output on the erase image",
        c4="posterior  P(L = a | image)", c4s="① × Σ over c″ of (② × ③),\nnormalised over the 137 cities.\nThe release looks like Seraing,\nyet Paris stays more likely.",
        others="(4 of 137 cities shown)",
        mpl="leakage metric mPL (formula unchanged)", mpl_f1="mPL(a, b) = | log post-odds(a : b) − log prior-odds(a : b) | /",
        ex="example, Paris vs Seraing:  | ln(0.211 / 0.296) | / 0.301  =  1.12   ≤   ε = 5",
        ex2="(0.211, 0.296 = the Σ term for a = Paris, Seraing;  0.301 = their distance in 1000 km)",
        curve="measured: mPL rises with ε, always ≤ ε", xl="ε (nats / 1000 km)", bound="bound mPL = ε", med="GeoRanker median",
        band="one distance d = geographic distance between cities (1000 km)   →   ε and mPL are both in nats / 1000 km",
        eps=f"all numbers: Paris image, ε = {EPS0:g}, release drawn at L′ = Seraing, scorer GeoRanker"),
    "zh": dict(
        title="思路：把噪声加在位置上，让机制和 mPL 使用同一个距离 d",
        orig="原图（红框：敏感线索区域）", L="真实城市 L", Lv="巴黎", mech="指数机制",
        mech_s="在 137 个候选城市上采样", Lp="假城市 L′", Lpv="Seraing（距 L 301 km）",
        render="重画（SD1.5）\n只看 L′ 与区域外画面", rel="发布图：区域按 L′ 重画，其余不变",
        att="攻击者（知道机制）：贝叶斯公式  P(L = a | 图) ∝ P(a) · P(图 | a)，再对假城市 c″ 求和",
        lhs="P(L = a | 图)  ∝", t1="先验(a)", t2="W_ε(c″ | a)", t3="似然(图 | c″)", sum="对 c″ 求和 Σ",
        c1="① 先验(a)", c1s="不看受保护区域时的信念\n= 模型看【擦除图】的输出\n（区域重画成不带地点的内容）",
        c2="② W_ε(c″ | a)", c2s="就是机制本身：真实城市是 a 时，\n抽到假城市 c″ 的概率。\n公式已知，不需要模型。\n行：真实城市 a；列：假城市 c″",
        c3="③ 似然(图 | c″)", c3s="发布图的区域有多像 c″\n= 模型看【发布图】的输出\n÷ 模型看擦除图的输出",
        c4="后验  P(L = a | 图)", c4s="① × Σ(② × ③)，\n在 137 个城市上归一化。\n图像 Seraing，\n但巴黎仍然更可能。",
        others="（137 个城市中的 4 个）",
        mpl="泄露指标 mPL（公式不变）", mpl_f1="mPL(a, b) = | log 后验几率(a : b) − log 先验几率(a : b) | /",
        ex="例：巴黎 vs Seraing：  | ln(0.211 / 0.296) | / 0.301  =  1.12   ≤   ε = 5",
        ex2="（0.211、0.296 是 a = 巴黎、Seraing 时的求和项；0.301 是两地距离，单位千公里）",
        curve="实测：mPL 随 ε 上升，恒 ≤ ε", xl="ε (nats / 1000 km)", bound="上界 mPL = ε", med="GeoRanker 中位数",
        band="同一个距离 d = 城市之间的地理距离（千公里）   →   ε 与 mPL 的单位都是 nats / 1000 km",
        eps=f"所有数字：巴黎这张图，ε = {EPS0:g}，本次抽到 L′ = Seraing，打分模型 GeoRanker"),
}


T["en"].update(
    att2="Attacker (knows the mechanism): where the formula comes from", img="image", dx=4.95,
    d1="① Bayes' rule", n1="P(a): belief from the unprotected part of the image",
    d2="② the fake city L′ is hidden: sum over it", n2="law of total probability",
    d3="③ two facts guaranteed by the design", n3a="drawing the fake city never looks at the image",
    n3b="the renderer never looks at the true city")
T["zh"].update(
    att2="攻击者（知道机制）：公式是怎么来的", img="图", dx=4.35,
    d1="① 贝叶斯公式", n1="P(a)：只看未受保护部分时的信念",
    d2="② 假城市 L′ 看不到：对它求和", n2="全概率公式",
    d3="③ 机制设计保证的两个事实", n3a="抽假城市时不看图",
    n3b="渲染时不看真实城市")


def numbers():
    g = data.geometry()
    D, C = g["D_km"], g["clusters"]
    jobs, table = scores.load("c1", "selected")
    item = next(i for i in jobs["images"] if "Paris" in i["gt_label"])
    r = table[item["image_id"]]
    L = item["gt_cluster"]
    idx = lambda s: next(i for i, c in enumerate(C) if c.startswith(s))  # noqa: E731
    cities = [("Paris", L), ("Saint-Ouen", idx("Saint-Ouen")), ("Seraing", idx("Seraing")), ("Seville", idx("Sev"))]
    ids = [i for _, i in cities]
    W = em.mechanism(D, EPS0)
    cS = idx("Seraing")
    qI, qE = scores.seed_mean(r[cS]), scores.seed_mean(r["erase"])
    ll = qI - qE
    ell = np.exp(ll - ll.max())
    score = W @ ell
    post = np.exp(qE) * score
    post /= post.sum()
    return dict(item=item, L=L, cS=cS, names=[n for n, _ in cities], prior=np.exp(qE)[ids], Wm=W[np.ix_(ids, ids)],
                like=ell[ids], score=score[ids], post=post[ids], D=D, ids=ids)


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
    nb = numbers()
    item = nb["item"]
    recs = {r["image_id"]: r for r in data.load_images()}
    rec = recs[item["image_id"]]
    region, _ = region_of(rec, item)
    orig = outline(np.asarray(data.load_image(rec)), region, width=5)
    rel = outline(np.asarray(Image.open(release_path(RUN, item["image_id"], nb["cS"], 0))), region, width=5)
    era = outline(np.asarray(Image.open(release_path(RUN, item["image_id"], "erase", 0))), region, width=5)
    main_ = json.loads((RESULTS / "main_georanker.json").read_text(encoding="utf-8"))["summary"]

    for lang, t in T.items():
        fig = plt.figure(figsize=(W_FIG, H_FIG), facecolor=PAPER)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W_FIG)
        ax.set_ylim(0, H_FIG)
        ax.axis("off")
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        inv = ax.transData.inverted()

        def rich(x, y, segs, size, gap=0.09):
            for text, color, bold in segs:
                tx = ax.text(x, y, text, fontproperties=fp(size, bold), color=color, va="center")
                bb = tx.get_window_extent(rend)
                x = inv.transform((bb.x1, bb.y0))[0] + gap
            return x

        def card(x, y, w, h, fc="#FFFFFF", ec=GRID, lw=1.2):
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.14", fc=fc, ec=ec, lw=lw))

        def arrow(x0, y0, x1, y1, color=BLUE):
            ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=20, lw=2.2, color=color))

        def inset(x, y, w, h, **kw):
            return fig.add_axes([x / W_FIG, y / H_FIG, w / W_FIG, h / H_FIG], **kw)

        def thumb(x, y, w, h, img):
            a = inset(x, y, w, h)
            a.imshow(img)
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_color(GRID)

        def bars(x, y, w, h, vals, color, fmt):
            a = inset(x, y, w, h, facecolor="none")
            ypos = np.arange(len(vals))[::-1]
            a.barh(ypos, vals, color=color, height=0.62)
            a.set_yticks(ypos)
            a.set_yticklabels(nb["names"], fontproperties=fp(8.5))
            a.set_xlim(0, max(vals) * 1.42)
            a.set_xticks([])
            for v, yy in zip(vals, ypos):
                a.text(v + max(vals) * 0.03, yy, fmt.format(v), va="center", fontproperties=fp(8.5), color=INK)
            for sp in a.spines.values():
                sp.set_visible(False)
            a.tick_params(length=0)

        ax.text(0.45, 11.35 + SHIFT, t["title"], fontproperties=fp(19, True), color=NAVY, va="center")

        # ---- top row: the mechanism ----
        yt, ht = 8.35 + SHIFT, 2.45
        thumb(0.45, yt, 1.8, ht, orig)
        ax.text(1.35, yt - 0.22, t["orig"], fontproperties=fp(10.5), color=MUTED, ha="center", va="center")
        arrow(2.4, yt + ht / 2, 3.0, yt + ht / 2)
        card(3.05, yt + 0.6, 2.0, 1.25)
        ax.text(3.27, yt + 1.53, t["L"], fontproperties=fp(11.5, True), color=BLUE, va="center")
        ax.text(3.27, yt + 1.05, t["Lv"], fontproperties=fp(16, True), color=INK, va="center")
        arrow(5.15, yt + ht / 2, 5.75, yt + ht / 2)
        card(5.8, yt + 0.35, 4.55, 1.75, fc=NAVY, ec=NAVY)
        ax.text(6.02, yt + 1.78, t["mech"], fontproperties=fp(11.5, True), color="#8FB8EE", va="center")
        rich(6.02, yt + 1.25, [("P(L′ = c′ | L) ∝ exp( −ε ·", "#FBFBF8", True), ("d(L, c′)", "#FFB38A", True),
                               ("/ 2 )", "#FBFBF8", True)], 14)
        ax.text(6.02, yt + 0.65, t["mech_s"], fontproperties=fp(10.5), color="#C9D6E8", va="center")
        arrow(10.45, yt + ht / 2, 11.05, yt + ht / 2)
        card(11.1, yt + 0.6, 2.45, 1.25)
        ax.text(11.32, yt + 1.53, t["Lp"], fontproperties=fp(11.5, True), color=BLUE, va="center")
        ax.text(11.32, yt + 1.05, t["Lpv"], fontproperties=fp(12.5, True), color=INK, va="center")
        ax.text(12.32, yt + 0.25, t["render"], fontproperties=fp(9.5), color=MUTED, ha="center", va="center")
        arrow(13.65, yt + ht / 2, 14.15, yt + ht / 2)
        thumb(14.2, yt, 1.66, ht, rel)
        ax.text(15.86, yt - 0.22, t["rel"], fontproperties=fp(10.5), color=MUTED, ha="right", va="center")

        # ---- middle: the attacker, term by term ----
        py, ph = 2.95, 4.9 + SHIFT
        card(0.45, py, 15.1, ph, fc="#F4F6FA", ec="#C9D3E3", lw=1.4)
        arrow(15.03, yt - 0.42, 15.03, py + ph + 0.04)
        ax.text(0.75, py + ph - 0.35, t["att2"], fontproperties=fp(12, True), color=BLUE, va="center")
        im = t["img"]
        steps = [
            (t["d1"], [(f"P(L = a | {im})  ∝", INK, True), ("P(a)", GREEN, True), ("×", INK, True),
                       (f"P({im} | L = a)", INK, True)], t["n1"]),
            (t["d2"], [(f"P({im} | L = a)  =  Σ", INK, True), ("P(L′ = c″ | L = a)", BLUE, True), ("×", INK, True),
                       (f"P({im} | L′ = c″, L = a)", ORANGE, True)], t["n2"]),
            (t["d3"], [("P(L′ = c″ | L = a)", BLUE, True), ("=", INK, True), ("W_ε(c″ | a)", BLUE, True)], t["n3a"]),
            ("", [(f"P({im} | L′ = c″, L = a)", ORANGE, True), ("=", INK, True),
                  (f"P({im} | L′ = c″)", ORANGE, True)], t["n3b"]),
        ]
        for k, (lab, segs, note) in enumerate(steps):
            yy = py + ph - 0.95 - 0.47 * k
            ax.text(0.75, yy, lab, fontproperties=fp(10.5, True), color=NAVY, va="center")
            xe = rich(t["dx"], yy, segs, 11.5, gap=0.1)
            ax.text(xe + 0.3, yy, note, fontproperties=fp(9.5), color=MUTED, va="center")
        fy = py + 4.9 - 0.95
        ax.plot([0.75, 15.25], [fy + 0.42, fy + 0.42], color="#C9D3E3", lw=1.0)
        x = rich(0.75, fy, [("→", INK, True), (t["lhs"], INK, True), (t["t1"], GREEN, True), ("×", INK, True),
                            ("Σ", INK, True), (t["t2"], BLUE, True), ("×", INK, True),
                            (t["t3"], ORANGE, True)], 16, gap=0.14)
        ax.text(x + 0.35, fy, t["eps"], fontproperties=fp(9.5), color=MUTED, va="center")
        cy, ch, cw = py + 0.22, 3.35, 3.42
        xs = [0.7, 4.43, 8.16, 11.89]
        heads = [(t["c1"], GREEN, t["c1s"]), (t["c2"], BLUE, t["c2s"]), (t["c3"], ORANGE, t["c3s"]),
                 (t["c4"], INK, t["c4s"])]
        for x0, (hd, col, sub) in zip(xs, heads):
            card(x0, cy, cw, ch, ec=col, lw=1.6)
            ax.text(x0 + 0.18, cy + ch - 0.3, hd, fontproperties=fp(11.5, True), color=col, va="center")
            ax.text(x0 + 0.18, cy + ch - 0.58, sub, fontproperties=fp(8.6), color="#3D3D3A", va="top", linespacing=1.35)
        for xo, sym in ((xs[1] - 0.155, "×"), (xs[2] - 0.155, "×"), (xs[3] - 0.155, "=")):
            ax.text(xo, cy + ch / 2, sym, fontproperties=fp(17, True), color=INK, ha="center", va="center")
        ax.text(xs[2] - 0.155, cy + ch / 2 - 0.45, "Σ", fontproperties=fp(13, True), color=INK, ha="center", va="center")
        # card 1: prior = scorer on the erase image
        thumb(xs[0] + cw - 0.88, cy + ch - 1.42, 0.72, 0.98, era)
        bars(xs[0] + 1.15, cy + 0.2, cw - 1.35, 1.35, nb["prior"], GREEN, "{:.3f}")
        # card 2: the mechanism matrix
        a = inset(xs[1] + 1.05, cy + 0.2, cw - 1.25, 1.42)
        a.imshow(nb["Wm"], cmap="Blues", vmin=0, vmax=nb["Wm"].max() * 1.6, aspect="auto")
        for i in range(4):
            for j in range(4):
                a.text(j, i, f"{nb['Wm'][i, j]:.3f}", ha="center", va="center", fontproperties=fp(7.6), color=INK)
        a.set_xticks(range(4))
        a.set_xticklabels([n[:7] for n in nb["names"]], fontproperties=fp(7.4))
        a.set_yticks(range(4))
        a.set_yticklabels(nb["names"], fontproperties=fp(8))
        a.tick_params(length=0, pad=2)
        for sp in a.spines.values():
            sp.set_color(GRID)
        # card 3: likelihood = release / erase
        thumb(xs[2] + cw - 0.88, cy + ch - 1.42, 0.72, 0.98, rel)
        bars(xs[2] + 1.15, cy + 0.2, cw - 1.35, 1.35, nb["like"], ORANGE, "{:.2f}")
        # card 4: posterior
        bars(xs[3] + 1.15, cy + 0.2, cw - 1.35, 1.35, nb["post"], "#3D4A63", "{:.3f}")
        ax.text(0.75, py + 0.1, "", fontproperties=fp(8))
        ax.text(15.35, cy + ch + 0.17, t["others"], fontproperties=fp(8.6), color=MUTED, ha="right", va="center")

        # ---- bottom: mPL and the measured curve ----
        by, bh = 1.05, 1.62
        arrow(13.6, py - 0.02, 13.6, by + bh + 0.06)
        card(3.95, by, 11.6, bh)
        ax.text(4.17, by + bh - 0.3, t["mpl"], fontproperties=fp(11.5, True), color=BLUE, va="center")
        rich(4.17, by + bh - 0.78, [(t["mpl_f1"], INK, True), ("d(a, b)", ORANGE, True)], 13)
        ax.text(4.17, by + 0.48, t["ex"], fontproperties=fp(10.5, True), color="#3D3D3A", va="center")
        ax.text(4.17, by + 0.18, t["ex2"], fontproperties=fp(8.6), color=MUTED, va="center")
        arrow(3.85, by + bh / 2, 3.3, by + bh / 2)
        a = inset(0.95, by + 0.3, 2.2, 1.1, facecolor="#FFFFFF")
        eps = np.array(main_["eps"])
        a.plot(eps, eps, color="#9A9890", lw=1.2)
        a.fill_between(eps, main_["aware_mean"]["q25"], main_["aware_mean"]["q75"], color=BLUE, alpha=0.18, lw=0)
        a.plot(eps, main_["aware_mean"]["median"], color=BLUE, lw=2.2)
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_ylim(2e-3, 60)
        a.tick_params(labelsize=6.5, colors=MUTED, length=2)
        a.set_xlabel(t["xl"], fontproperties=fp(7.5), color=MUTED, labelpad=1)
        a.set_ylabel("mPL", fontproperties=fp(7.5), color=MUTED, labelpad=1)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            a.spines[sp].set_color(GRID)
        ax.text(2.0, by + bh + 0.02, t["curve"], fontproperties=fp(9.5, True), color=NAVY, ha="center", va="center")

        card(0.45, 0.2, 15.1, 0.58, fc="#FDEDE3", ec=ORANGE, lw=1.4)
        ax.text(8.0, 0.49, t["band"], fontproperties=fp(12.5, True), color="#9A3D12", ha="center", va="center")
        fig.savefig(RESULTS / f"fig_idea_full_{lang}.png", dpi=160, facecolor=PAPER)
        plt.close(fig)
        print(RESULTS / f"fig_idea_full_{lang}.png")
    print({k: np.round(nb[k], 4).tolist() for k in ("prior", "like", "score", "post")})
    print(np.round(nb["Wm"], 3).tolist())


if __name__ == "__main__":
    main()
