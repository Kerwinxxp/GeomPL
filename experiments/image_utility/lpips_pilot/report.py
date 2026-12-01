"""Plot and summarize the fixed 10-image, draw-0 LPIPS pilot.

Reads measured JSONL only. No model inference or changes to input images.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT = ROOT / "output/reports/image_utility_lpips10_draw0_20260917"
EPS = [2, 4, 6, 8, 10]
CASES = [
    "statue", "tram", "stone_column", "ornate_clock", "building",
    "standing_statue", "serpent_sculpture", "dragon_sculpture",
    "stone_tower", "stone_cottage",
]
METHODS = ["laplace", "exponential"]
METRICS = ["mse_full", "ssim_full", "lpips_full"]
COLOR = {"laplace": "#187D8D", "exponential": "#BC833C"}
LABEL = {"laplace": "Laplace", "exponential": "Exponential"}
MARK = {"laplace": "o", "exponential": "s"}
INK, MUTED = "#233D4A", "#667580"
TOL = 1e-8

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"],
    "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 11,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": "#B7C1C8", "axes.linewidth": .7,
    "grid.color": "#E7EBEE", "grid.linewidth": .7,
    "legend.frameon": False, "pdf.fonttype": 42,
})


def load_rows(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    expected = {(c, "original", None) for c in CASES}
    expected.update((c, m, e) for c in CASES for m in METHODS for e in EPS)
    index = {}
    image_ids = {}
    for row in rows:
        key = (row["case"], row["mechanism"], row["epsilon"])
        if key in index:
            raise ValueError(f"Duplicate observation: {key}")
        if row["draw_index"] != 0:
            raise ValueError(f"Unexpected noise draw: {key}")
        for metric in METRICS:
            if not np.isfinite(row[metric]):
                raise ValueError(f"Non-finite {metric}: {key}")
        index[key] = row
        image_ids.setdefault(row["case"], set()).add(row["image_id"])
    if set(index) != expected or any(len(v) != 1 for v in image_ids.values()):
        raise ValueError("Expected exactly the frozen 10 images and all 110 views")
    if len({next(iter(v)) for v in image_ids.values()}) != 10:
        raise ValueError("The ten cases must identify ten distinct images")
    for c in CASES:
        original = index[c, "original", None]
        if abs(original["lpips_full"]) > 1e-6:
            raise ValueError(f"Original-to-itself LPIPS is nonzero: {c}")
    return rows, index


def stats(values):
    values = np.asarray(values, dtype=float)
    return {
        "n": len(values), "mean": float(values.mean()),
        "median": float(np.median(values)),
        "std": float(values.std(ddof=1)),
        "min": float(values.min()), "max": float(values.max()),
    }


def summarize(index):
    groups, paired = [], []
    for method in METHODS:
        for e in EPS:
            for metric in METRICS:
                values = [index[c, method, e][metric] for c in CASES]
                groups.append(dict(mechanism=method, epsilon=e, metric=metric,
                                   **stats(values)))
    for e in EPS:
        for metric in METRICS:
            differences = np.array([
                index[c, "exponential", e][metric] - index[c, "laplace", e][metric]
                for c in CASES
            ])
            exp_better = differences > TOL if metric == "ssim_full" else differences < -TOL
            lap_better = differences < -TOL if metric == "ssim_full" else differences > TOL
            paired.append(dict(epsilon=e, metric=metric,
                               difference="Exponential minus Laplace",
                               exponential_better_images=int(exp_better.sum()),
                               laplace_better_images=int(lap_better.sum()),
                               ties=int((np.abs(differences) <= TOL).sum()),
                               **stats(differences)))
    within_image, monotonic = [], []
    for method in METHODS:
        for c in CASES:
            lp = np.array([index[c, method, e]["lpips_full"] for e in EPS])
            record = dict(case=c, mechanism=method, epsilon_order=EPS,
                          lpips_values=lp.tolist(),
                          nonincreasing=bool(np.all(np.diff(lp) <= TOL)),
                          descending_steps=int(np.sum(np.diff(lp) < -TOL)),
                          reversed_steps=int(np.sum(np.diff(lp) > TOL)),
                          weak_minus_strong=float(lp[-1] - lp[0]))
            monotonic.append(record)
            for metric in ["mse_full", "ssim_full"]:
                other = np.array([index[c, method, e][metric] for e in EPS])
                rho = float(spearmanr(lp, other).statistic) if np.ptp(lp) and np.ptp(other) else None
                within_image.append(dict(case=c, mechanism=method,
                                         compared_metric=metric, n_epsilon=5,
                                         spearman_rho=rho))
    return dict(
        complete=True, images=10, views=110, draw_index=0,
        cases=CASES, epsilons=EPS,
        metric_scope="Whole image; native saved RGB; exact original reference",
        aggregation="Equal image weight. Sample SD describes images, not a confidence interval.",
        scope_note="Historical pilot cohort; one saved draw; descriptive analysis, not population or seed-robustness inference.",
        difference_tolerance=TOL, groups=groups, paired_differences=paired,
        lpips_monotonicity=monotonic, within_image_correlations=within_image,
    )


def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", zorder=0)
    ax.set_xticks(EPS)
    ax.set_xlim(1.6, 10.4)
    ax.tick_params(length=3)


def handles():
    return [Line2D([], [], color=COLOR[m], marker=MARK[m], lw=2.2,
                   markeredgecolor="white", markeredgewidth=.6,
                   label=LABEL[m]) for m in METHODS]


def save(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=220, facecolor="white")
    fig.savefig(output / f"{name}.pdf", facecolor="white")
    plt.close(fig)


def mean_curves(index, output):
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.6))
    fig.subplots_adjust(left=.065, right=.978, top=.71, bottom=.25, wspace=.30)
    fig.text(.055, .947, "Image utility as noise weakens", fontsize=18, fontweight="bold")
    fig.text(.055, .882, "10 im2gps images  |  All cue regions  |  Default draw 0  |  Whole-image metrics",
             fontsize=10, color=MUTED)
    fig.legend(handles=handles(), loc="upper right", bbox_to_anchor=(.982, .862),
               ncol=2, fontsize=10)
    configs = [
        ("mse_full", "Pixel error", "MSE (lower is better)", 0),
        ("ssim_full", "Structural similarity", "SSIM (higher is better)", 1),
        ("lpips_full", "Perceptual difference", "LPIPS (lower is better)", 0),
    ]
    for letter, ax, (metric, title, ylabel, baseline) in zip("abc", axes, configs):
        style_axis(ax)
        ax.set_title(f"({letter})  {title}", loc="left", pad=12, fontweight="bold")
        upper = 0
        for m in METHODS:
            y = [np.mean([index[c, m, e][metric] for c in CASES]) for e in EPS]
            upper = max(upper, max(y))
            ax.plot(EPS, y, color=COLOR[m], marker=MARK[m], lw=2.2, ms=5.5,
                    markeredgecolor="white", markeredgewidth=.6, zorder=3)
        ax.axhline(baseline, color="#7C8790", ls=(0, (4, 3)), lw=1, zorder=1)
        ax.set_ylim((0, 1.06) if baseline else (0, max(upper * 1.18, .01)))
        ax.set_ylabel(ylabel)
        ax.set_xlabel(r"Noise parameter $\epsilon$", labelpad=7)
        ax.text(.98 if baseline else .035, .945 if baseline else .055,
                f"Original = {baseline}", transform=ax.transAxes,
                ha="right" if baseline else "left", va="top" if baseline else "bottom",
                color=MUTED, fontsize=8.5,
                bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=1))
    fig.text(.055, .104, r"Larger $\epsilon$ = weaker noise. Points are means over the same 10 images; the original is the utility reference.",
             fontsize=9, color=MUTED)
    fig.text(.055, .049, "Native-resolution measurements. One saved noise draw; no seed-robustness or population claim.",
             fontsize=8.6, color=MUTED)
    save(fig, output, "01_utility_epsilon")


def individual_curves(index, output):
    fig, axes = plt.subplots(2, 5, figsize=(14.1, 6.1), sharex=True, sharey=True)
    fig.subplots_adjust(left=.066, right=.98, top=.775, bottom=.20, wspace=.20, hspace=.42)
    fig.text(.055, .951, "Perceptual change in each image", fontsize=18, fontweight="bold")
    fig.text(.055, .889, "LPIPS to the original  |  Lower is better  |  Shared vertical scale  |  Default draw 0",
             fontsize=10, color=MUTED)
    fig.legend(handles=handles(), loc="upper right", bbox_to_anchor=(.98, .863), ncol=2)
    maximum = max(index[c, m, e]["lpips_full"] for c in CASES for m in METHODS for e in EPS)
    for ax, c in zip(axes.flat, CASES):
        style_axis(ax)
        ax.set_title(c.replace("_", " ").capitalize(), loc="left", fontweight="bold", fontsize=10.5)
        for m in METHODS:
            ax.plot(EPS, [index[c, m, e]["lpips_full"] for e in EPS],
                    color=COLOR[m], marker=MARK[m], lw=1.8, ms=4.2,
                    markeredgecolor="white", markeredgewidth=.5)
        ax.axhline(0, color="#7C8790", ls=(0, (4, 3)), lw=1)
        ax.set_ylim(0, max(maximum * 1.1, .01))
    for ax in axes[:, 0]:
        ax.set_ylabel("LPIPS")
    for ax in axes[-1]:
        ax.set_xlabel(r"Noise parameter $\epsilon$")
    fig.text(.055, .099, "Each panel tracks the same original image through five saved noise levels. Original-to-itself LPIPS = 0.",
             fontsize=9, color=MUTED)
    fig.text(.055, .047, r"Larger $\epsilon$ = weaker noise. Cohort fixed by the earlier 10-image experiment, before this LPIPS evaluation.",
             fontsize=8.7, color=MUTED)
    save(fig, output, "02_lpips_all10")


def examples(index, output):
    cases = CASES[:3]
    columns = [("original", None)] + [(m, e) for m in METHODS for e in [2, 6, 10]]
    fig, axes = plt.subplots(3, 7, figsize=(14.6, 9.7))
    fig.subplots_adjust(left=.047, right=.992, top=.857, bottom=.083, wspace=.08, hspace=.26)
    fig.text(.047, .963, "The saved images behind the measurements", fontsize=17, fontweight="bold")
    fig.text(.047, .925, "Statue, tram and stone column  |  Default draw 0  |  All cue regions perturbed",
             color=MUTED, fontsize=10)
    for j, (m, e) in enumerate(columns):
        title = "Original" if m == "original" else LABEL[m] + "\n" + rf"$\epsilon = {e}$"
        axes[0, j].set_title(title, fontsize=10, pad=9,
                             color=INK if m == "original" else COLOR[m])
    for i, c in enumerate(cases):
        for j, (m, e) in enumerate(columns):
            row = index[c, m, e]
            path = Path(row["source_path"])
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["source_sha256"]:
                raise ValueError(f"Changed visualization input: {path}")
            with Image.open(path) as im:
                axes[i, j].imshow(im.convert("RGB"))
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            for spine in axes[i, j].spines.values():
                spine.set_visible(False)
            if j == 0:
                axes[i, j].set_ylabel(c.replace("_", " ").capitalize(), fontsize=10, labelpad=9)
            if m != "original":
                axes[i, j].set_xlabel(f"LPIPS {row['lpips_full']:.3f}", fontsize=8.7, labelpad=4)
    fig.text(.047, .035, "Full frames are fitted for display only. All metrics use the native saved pixels, without resizing.",
             color=MUTED, fontsize=9)
    save(fig, output, "03_three_examples")


def write_outputs(summary, input_path, output):
    summary["input_path"] = str(input_path.resolve())
    summary["input_sha256"] = hashlib.sha256(input_path.read_bytes()).hexdigest()
    summary["report_code_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary["groups"][0]))
        writer.writeheader()
        writer.writerows(summary["groups"])
    with (output / "paired_differences.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary["paired_differences"][0]))
        writer.writeheader()
        writer.writerows(summary["paired_differences"])
    with (output / "within_image_correlations.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary["within_image_correlations"][0]))
        writer.writeheader()
        writer.writerows(summary["within_image_correlations"])
    lookup = {(g["mechanism"], g["epsilon"], g["metric"]): g for g in summary["groups"]}
    lines = [
        "# 10 张图的 LPIPS 试验", "",
        "使用之前已固定的 10 张图片、默认 draw 0 和两种机制的现有加噪图。"
        "每种机制取 ε = 2、4、6、8、10；连同原图共 110 个版本。所有 utility 均以对应原图为参考，"
        "按保存的原始分辨率计算，不重新生成噪声。", "",
        "MSE 和 LPIPS 越低越好；SSIM 越高越好。LPIPS 衡量预训练视觉特征中的感知差异，"
        "不等于地理隐私、人工质量评分或下游任务准确率。LPIPS 的理想值为 0，"
        "但并非限制在 [0, 1] 内；个别结果大于 1 本身不表示计算出错。", "",
        "| 机制 | ε | 平均 MSE | 平均 SSIM | 平均 LPIPS |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for m in METHODS:
        for e in EPS:
            values = [lookup[m, e, metric]["mean"] for metric in METRICS]
            lines.append(f"| {LABEL[m]} | {e} | {values[0]:.5f} | {values[1]:.4f} | {values[2]:.4f} |")
    lines += ["", "逐图检查：", ""]
    for m in METHODS:
        records = [r for r in summary["lpips_monotonicity"] if r["mechanism"] == m]
        n_mono = sum(r["nonincreasing"] for r in records)
        n_end = sum(r["weak_minus_strong"] < -TOL for r in records)
        first, last = [lookup[m, e, "lpips_full"]["mean"] for e in [2, 10]]
        lines.append(f"- {LABEL[m]}：平均 LPIPS 从 ε = 2 的 {first:.4f} 变为 ε = 10 的 {last:.4f}；"
                     f"{n_end}/10 张的端点下降，{n_mono}/10 张在五档 ε 上单调不增（容差 {TOL:g}）。")
    lines += ["", "各指标的趋势关系：", ""]
    for metric in ["mse_full", "ssim_full"]:
        rho = [r["spearman_rho"] for r in summary["within_image_correlations"]
               if r["compared_metric"] == metric and r["spearman_rho"] is not None]
        if rho:
            lines.append(f"- LPIPS 与 {metric}：{len(rho)} 条逐图、逐机制曲线的 Spearman 相关系数"
                         f"范围为 {min(rho):.3f} 至 {max(rho):.3f}。")
    lines += ["", "若这些相关系数接近 ±1，说明在当前像素噪声扫描中，各指标的排序趋势高度一致。"
              "新增 LPIPS 提供了不同定义的测量，但不能据此声称获得了独立的趋势证据。"]
    lines += ["", "相关性按同一张图、同一机制的五档 ε 分别计算，结果保存在 `within_image_correlations.csv`。"
              "这样避免把不同保护面积的图片直接混合后，仅用总体相关性解释指标关系。"
              "五个点上的相关性仅作描述，不能证明指标等价或独立。", "",
              "两种机制的配对差值（指数机制减 Laplace）保存在 `paired_differences.csv`；"
              "MSE、LPIPS 的差值为负表示指数机制更低，SSIM 的差值为正表示指数机制更高。", "",
              "这是历史 10 图的小规模试验，并非新抽取的随机样本；仅测一个保存的随机实现。"
              "均值按图片等权，标准差描述图片间差异，不是置信区间。这里只比较同一数值 ε 下的视觉 utility，"
              "不声称两种机制具有相同城市隐私泄露，也不建立城市 mPL 的理论保证。", "",
              "下一步：在本地完整 200 张上补测 LPIPS，保留当前 draw 0、原始分辨率及相同参数，"
              "再结合已测 mPL 检查隐私与视觉保真度之间的关系。", "",
              "图：`01_utility_epsilon`、`02_lpips_all10`、`03_three_examples`，均有 PNG 和 PDF。", ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_OUT / "lpips_metrics.jsonl")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    _, index = load_rows(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = summarize(index)
    mean_curves(index, args.output)
    individual_curves(index, args.output)
    examples(index, args.output)
    write_outputs(summary, args.input, args.output)
    print(json.dumps(dict(complete=True, images=10, views=110, output=str(args.output)), indent=2))


if __name__ == "__main__":
    main()
