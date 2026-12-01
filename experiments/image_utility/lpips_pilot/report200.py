"""Validate, summarize, and plot the full im2gps3k draw-0 LPIPS experiment.

Read-only with respect to images and measurements. No model inference.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import report as style

plt = style.plt
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT = ROOT / "output/reports/image_utility_lpips200_draw0_20260917"
EPS = [2, 4, 6, 8, 10]
METHODS = ["laplace", "exponential"]
METRICS = ["mse_full", "ssim_full", "lpips_full"]
TOL = 1e-8
N = 200


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rows(path):
    output = path.parent
    run = json.loads((output / "run_info.json").read_text(encoding="utf-8"))
    selected = json.loads((output / "selected_inputs.json").read_text(encoding="utf-8"))
    if run["status"] != "complete" or run["n_images"] != N or run["n_rows"] != N * 11:
        raise ValueError("The full 200-image measurement run is not complete")
    if run["result_sha256"] != sha256(path):
        raise ValueError("The raw measurement hash differs from run_info.json")
    cases = run["case_order"]
    if len(cases) != N or len(set(cases)) != N or cases != selected["case_order"]:
        raise ValueError("Expected 200 unique cases in the recorded cohort order")
    if cases[:3] != ["statue", "tram", "stone_column"]:
        raise ValueError("The established three examples must be first in display order")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    expected = {(c, "original", None) for c in cases}
    expected.update((c, m, e) for c in cases for m in METHODS for e in EPS)
    source_index = {(r["case"], r["mechanism"], r["epsilon"]): r for r in selected["records"]}
    if len(source_index) != N * 11 or set(source_index) != expected:
        raise ValueError("The selected input manifest is incomplete")
    index, ids = {}, {}
    for row in rows:
        key = (row["case"], row["mechanism"], row["epsilon"])
        if key in index or key not in expected or row["draw_index"] != 0:
            raise ValueError(f"Unexpected or duplicated observation: {key}")
        for field, value in source_index[key].items():
            if row[field] != value:
                raise ValueError(f"Saved source field changed: {key}, {field}")
        for metric in METRICS:
            if not np.isfinite(row[metric]):
                raise ValueError(f"Non-finite {metric}: {key}")
        index[key] = row
        ids.setdefault(row["case"], set()).add(row["image_id"])
    if set(index) != expected or any(len(v) != 1 for v in ids.values()):
        raise ValueError("The measured image and condition coverage is incomplete")
    if len({next(iter(v)) for v in ids.values()}) != N:
        raise ValueError("Expected 200 distinct image IDs")
    for c in cases:
        orig = index[c, "original", None]
        if abs(orig["lpips_full"]) > 1e-6 or abs(orig["mse_full"]) > 1e-9 or abs(orig["ssim_full"] - 1) > 1e-6:
            raise ValueError(f"Original identity check failed: {c}")
        refs = {(index[c, m, e]["original_sha256"], index[c, m, e]["mask_sha256"])
                for m, e in [("original", None)] + [(m, e) for m in METHODS for e in EPS]}
        if len(refs) != 1:
            raise ValueError(f"Original or mask changed across conditions: {c}")
    return rows, index, cases, run


def stats(values):
    result = style.stats(values)
    result.update({f"q{q:02d}": float(np.percentile(values, q)) for q in [10, 25, 75, 90]})
    return result


def summarize(index, cases):
    groups, paired, monotonic, correlations = [], [], [], []
    for m in METHODS:
        for e in EPS:
            for metric in METRICS:
                groups.append(dict(mechanism=m, epsilon=e, metric=metric,
                                   **stats([index[c, m, e][metric] for c in cases])))
    for e in EPS:
        for metric in METRICS:
            d = np.array([index[c, "exponential", e][metric] - index[c, "laplace", e][metric]
                          for c in cases])
            exp_better = d > TOL if metric == "ssim_full" else d < -TOL
            lap_better = d < -TOL if metric == "ssim_full" else d > TOL
            paired.append(dict(epsilon=e, metric=metric, difference="Exponential minus Laplace",
                               exponential_better_images=int(exp_better.sum()),
                               laplace_better_images=int(lap_better.sum()),
                               ties=int((np.abs(d) <= TOL).sum()), **stats(d)))
    for m in METHODS:
        for c in cases:
            lp = np.array([index[c, m, e]["lpips_full"] for e in EPS])
            monotonic.append(dict(case=c, image_id=index[c, m, EPS[0]]["image_id"],
                                  mechanism=m, epsilon_order=EPS, lpips_values=lp.tolist(),
                                  nonincreasing=bool(np.all(np.diff(lp) <= TOL)),
                                  descending_steps=int(np.sum(np.diff(lp) < -TOL)),
                                  reversed_steps=int(np.sum(np.diff(lp) > TOL)),
                                  weak_minus_strong=float(lp[-1] - lp[0])))
            for metric in ["mse_full", "ssim_full"]:
                other = np.array([index[c, m, e][metric] for e in EPS])
                rho = float(spearmanr(lp, other).statistic) if np.ptp(lp) and np.ptp(other) else None
                correlations.append(dict(case=c, image_id=index[c, m, EPS[0]]["image_id"],
                                         mechanism=m, compared_metric=metric, n_epsilon=5,
                                         spearman_rho=rho))
    return dict(complete=True, images=N, views=N * 11, draw_index=0, cases=cases,
                epsilons=EPS, metric_scope="Whole image; native saved RGB; exact original reference",
                lpips="Official LPIPS AlexNet v0.1, scalar, native resolution, normalize=True",
                aggregation="Equal image weight; SD and quantiles describe between-image variation, not confidence intervals.",
                scope_note="Full frozen local im2gps3k cohort; first saved draw for each image; no seed robustness claim.",
                difference_tolerance=TOL, groups=groups, paired_differences=paired,
                lpips_monotonicity=monotonic, within_image_correlations=correlations)


def mean_curves(index, cases, output):
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.6))
    fig.subplots_adjust(left=.065, right=.978, top=.71, bottom=.25, wspace=.30)
    fig.text(.055, .947, "Image utility as noise weakens", fontsize=18, fontweight="bold")
    fig.text(.055, .882, "200 im2gps3k images  |  All cue regions  |  Default draw 0  |  Whole-image metrics",
             fontsize=10, color=style.MUTED)
    fig.legend(handles=style.handles(), loc="upper right", bbox_to_anchor=(.982, .862), ncol=2, fontsize=10)
    configs = [
        ("mse_full", "Pixel error", "MSE (lower is better)", 0),
        ("ssim_full", "Structural similarity", "SSIM (higher is better)", 1),
        ("lpips_full", "Perceptual difference", "LPIPS (lower is better)", 0),
    ]
    for letter, ax, (metric, title, ylabel, baseline) in zip("abc", axes, configs):
        style.style_axis(ax)
        ax.set_title(f"({letter})  {title}", loc="left", pad=12, fontweight="bold")
        upper = 0
        for m in METHODS:
            y = [np.mean([index[c, m, e][metric] for c in cases]) for e in EPS]
            upper = max(upper, max(y))
            ax.plot(EPS, y, color=style.COLOR[m], marker=style.MARK[m], lw=2.2, ms=5.5,
                    markeredgecolor="white", markeredgewidth=.6, zorder=3)
        ax.axhline(baseline, color="#7C8790", ls=(0, (4, 3)), lw=1, zorder=1)
        ax.set_ylim((0, 1.06) if baseline else (0, max(upper * 1.18, .01)))
        ax.set_ylabel(ylabel)
        ax.set_xlabel(r"Noise parameter $\epsilon$", labelpad=7)
        ax.text(.98 if baseline else .035, .945 if baseline else .055,
                f"Original = {baseline}", transform=ax.transAxes,
                ha="right" if baseline else "left", va="top" if baseline else "bottom",
                color=style.MUTED, fontsize=8.5,
                bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=1))
    fig.text(.055, .104, r"Larger $\epsilon$ = weaker noise. Points are equal-weight means over the same 200 images.",
             fontsize=9, color=style.MUTED)
    fig.text(.055, .049, "The exact original is the utility reference. Native-resolution measurements; one saved noise draw.",
             fontsize=8.6, color=style.MUTED)
    style.save(fig, output, "01_utility_epsilon")


def distribution_curves(index, cases, summary, output):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.6), sharey=True)
    fig.subplots_adjust(left=.072, right=.98, top=.77, bottom=.22, wspace=.19)
    fig.text(.058, .949, "Perceptual change across all 200 images", fontsize=18, fontweight="bold")
    fig.text(.058, .883, "LPIPS to the original  |  Lower is better  |  Default draw 0", fontsize=10, color=style.MUTED)
    maximum = max(index[c, m, e]["lpips_full"] for c in cases for m in METHODS for e in EPS)
    for ax, m, letter in zip(axes, METHODS, "ab"):
        matrix = np.array([[index[c, m, e]["lpips_full"] for e in EPS] for c in cases])
        style.style_axis(ax)
        for values in matrix:
            ax.plot(EPS, values, color="#98A3AA", alpha=.13, lw=.6, zorder=1)
        q25, median, q75 = np.percentile(matrix, [25, 50, 75], axis=0)
        ax.fill_between(EPS, q25, q75, color=style.COLOR[m], alpha=.20, zorder=2)
        ax.plot(EPS, median, color=style.COLOR[m], marker=style.MARK[m], lw=2.5, ms=6,
                markeredgecolor="white", markeredgewidth=.6, zorder=4)
        ax.set_title(f"({letter})  {style.LABEL[m]}", loc="left", color=style.COLOR[m], fontweight="bold", pad=13)
        n_mono = sum(r["nonincreasing"] for r in summary["lpips_monotonicity"] if r["mechanism"] == m)
        ax.text(.98, .94, f"{n_mono}/200 curves decrease\nwithout a reversal", transform=ax.transAxes,
                fontsize=9, ha="right", va="top", color=style.INK,
                bbox=dict(facecolor="white", edgecolor="none", alpha=.9, pad=3))
        ax.set_ylim(0, maximum * 1.10)
        ax.set_xlabel(r"Noise parameter $\epsilon$", labelpad=8)
        ax.axhline(0, color="#7C8790", ls=(0, (4, 3)), lw=1)
    axes[0].set_ylabel("LPIPS")
    fig.text(.058, .112, "Gray lines: individual images. Bold lines: medians. Shaded bands: middle 50% of images (IQR).",
             fontsize=9, color=style.MUTED)
    fig.text(.058, .054, r"The bands describe image-to-image variation, not confidence intervals. Larger $\epsilon$ = weaker noise.",
             fontsize=8.8, color=style.MUTED)
    style.save(fig, output, "02_lpips_distribution200")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(summary, input_path, output, run):
    summary["input_path"] = str(input_path.resolve())
    summary["input_sha256"] = sha256(input_path)
    summary["report_code_sha256"] = sha256(__file__)
    summary["shared_style_code_sha256"] = sha256(style.__file__)
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    for field, filename in [("groups", "summary.csv"), ("paired_differences", "paired_differences.csv"),
                            ("within_image_correlations", "within_image_correlations.csv"),
                            ("lpips_monotonicity", "lpips_monotonicity.csv")]:
        write_csv(output / filename, summary[field])
    lookup = {(g["mechanism"], g["epsilon"], g["metric"]): g for g in summary["groups"]}
    lines = [
        "# 200 张图的图像效用实验", "",
        "已完成本地 im2gps3k 固定 200 张图片的 LPIPS 测量：默认 draw 0，两种像素加噪机制，"
        "ε = 2、4、6、8、10，共 2,000 张加噪图和 200 张原图。复用保存的加噪图，"
        "MSE 和 SSIM 保留已有测量；未重新生成噪声。draw 0 表示每张图的第一个保存实现，"
        "不表示所有图片使用相同的数值种子 0。", "",
        "LPIPS 使用官方 AlexNet v0.1 标量指标，以每张图片对应的原图为参考，"
        "按原始分辨率计算，不裁剪、不缩放。三项指标均按整张图计算，再按图片等权汇总。"
        "MSE、LPIPS 越低表示失真越少；SSIM 越高表示结构越相似。", "",
        "## 平均结果", "",
        "| 机制 | ε | MSE ↓ | SSIM ↑ | LPIPS ↓ |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for m in METHODS:
        for e in EPS:
            v = [lookup[m, e, metric]["mean"] for metric in METRICS]
            lines.append(f"| {style.LABEL[m]} | {e} | {v[0]:.5f} | {v[1]:.4f} | {v[2]:.4f} |")
    lines += ["", "## 逐图趋势", ""]
    for m in METHODS:
        records = [r for r in summary["lpips_monotonicity"] if r["mechanism"] == m]
        first, last = [lookup[m, e, "lpips_full"]["mean"] for e in [2, 10]]
        n_mono = sum(r["nonincreasing"] for r in records)
        n_end = sum(r["weak_minus_strong"] < -TOL for r in records)
        reversals = sum(r["reversed_steps"] for r in records)
        lines.append(f"- {style.LABEL[m]}：平均 LPIPS 从 {first:.4f} 降至 {last:.4f}；"
                     f"{n_end}/200 张的 ε = 10 端点低于 ε = 2，{n_mono}/200 张在五档 ε 上单调不增，"
                     f"800 个相邻区间中有 {reversals} 个反向区间（容差 {TOL:g}）。")
    lines += ["", "## 两种机制的配对比较", "",
              "| ε | 指数机制 − Laplace 的平均 LPIPS | Laplace 更低的图片数 | 指数机制更低的图片数 |",
              "| ---: | ---: | ---: | ---: |"]
    for e in EPS:
        pair = next(r for r in summary["paired_differences"] if r["epsilon"] == e and r["metric"] == "lpips_full")
        lines.append(f"| {e} | {pair['mean']:+.4f} | {pair['laplace_better_images']}/200 | {pair['exponential_better_images']}/200 |")
    lines += ["", "这里只是在相同数值 ε 下比较视觉保真度，不能把它解释为相同城市隐私水平下的机制优劣。"
              "已结合已有 GeoRanker mPL 绘制 `04_privacy_utility.png/pdf`，详见 `TRADEOFF.md`。"
              "两种机制在每个面板内共用同一参照分布。", "",
              "## 指标间关系", ""]
    for metric in ["mse_full", "ssim_full"]:
        rho = [r["spearman_rho"] for r in summary["within_image_correlations"]
               if r["compared_metric"] == metric and r["spearman_rho"] is not None]
        if rho:
            lines.append(f"- 逐图、逐机制计算五档 ε 的 Spearman 相关性：LPIPS 与 {metric} 的相关系数"
                         f"中位数为 {np.median(rho):.3f}，范围 {min(rho):.3f} 至 {max(rho):.3f}（{len(rho)} 条曲线）。")
    lines += ["", "LPIPS 补充了视觉特征层面的度量；如果当前噪声扫描下相关系数接近 ±1，"
              "应将其视为不同定义下的一致趋势，而非独立的趋势证据。LPIPS 不等于人工质量评分，"
              "也不等于隐私泄露；它的数值不保证在 [0, 1] 内。", "",
              "## 核对与范围", "",
              "- 200 个不同 image ID，每图具有两种机制 × 五档 ε 的完整配对结果，均为 draw 0。",
              "- 原图对自身的 MSE、LPIPS 为 0，SSIM 为 1；来源字段和文件哈希与保存的输入清单一致。",
              "- 主图是图片等权平均；分布图的阴影为图片间四分位区间，不是置信区间。",
              "- 只测一个保存的随机实现，尚未检验跨种子的稳定性。整图分数也受被保护区域面积影响。", "",
              "## 输出", "",
              "- `01_utility_epsilon.png/pdf`：三项 utility 随 ε 变化的均值曲线。",
              "- `02_lpips_distribution200.png/pdf`：全部 200 张图的 LPIPS 轨迹与四分位区间。",
              "- `03_three_examples.png/pdf`：雕像、电车、石柱的原图及 ε = 2、6、10 的实际加噪图。",
              "- `04_privacy_utility.png/pdf`：GeoRanker 的 mPL–LPIPS 曲线；分别展示两种共用参照和均值对／最坏对统计量。",
              "- `lpips_mpl_joined.csv`、`tradeoff_summary.json`、`TRADEOFF.md`：逐图隐私—效用配对数据、汇总和参照说明。",
              "- `lpips_metrics.jsonl/csv`：逐图原始结果；`summary.csv`：聚合结果。",
              "- `paired_differences.csv`、`lpips_monotonicity.csv`、`within_image_correlations.csv`：配对比较、单调性和相关性。", "",
              "下一步：固定同一泄露目标或预算超限率，比较两种机制保留的视觉质量。"
              "若需要检验随机稳定性，再补充默认 draw 0 之外的随机实现。", ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    (output / "report200_snapshot.py").write_bytes(Path(__file__).read_bytes())
    (output / "report_style_snapshot.py").write_bytes(Path(style.__file__).read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_OUT / "lpips_metrics.jsonl")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    _, index, cases, run = load_rows(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = summarize(index, cases)
    mean_curves(index, cases, args.output)
    distribution_curves(index, cases, summary, args.output)
    style.CASES = cases
    style.examples(index, args.output)
    write_outputs(summary, args.input, args.output, run)
    print(json.dumps(dict(complete=True, images=N, views=N * 11, output=str(args.output)), indent=2))


if __name__ == "__main__":
    main()
