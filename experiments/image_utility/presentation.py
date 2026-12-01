"""Presentation-only redraw from verified draw-0 utility results.

No inference, noise resampling, aggregation changes, or overwrites of v1 plots.
"""
from pathlib import Path
from datetime import datetime, timezone
import json
import shutil
import zipfile

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from PIL import Image

from report import DEFAULT_OUT, EPS, uget, lget, read, rows, sha

OUT = DEFAULT_OUT / 'visuals_v2'
C = {'laplace': '#B45F3B', 'exponential': '#167D8D'}
NAMES = {'laplace': 'Laplace', 'exponential': 'Exponential'}
MARK = {'laplace': 'o', 'exponential': 's'}
INK = '#1F3548'
MUTED = '#596775'
UNIT = 'nats / 1,000 km'

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
    'font.size': 10.5, 'axes.titlesize': 12, 'axes.labelsize': 10.5,
    'xtick.labelsize': 10, 'ytick.labelsize': 10,
    'text.color': INK, 'axes.labelcolor': INK,
    'xtick.color': MUTED, 'ytick.color': MUTED,
    'axes.edgecolor': '#B8C1C9', 'axes.linewidth': .65,
    'grid.color': '#E8ECF0', 'grid.linewidth': .7,
    'legend.frameon': False, 'pdf.fonttype': 42,
})


def header(fig, title, subtitle):
    fig.text(.055, .968, title, fontsize=18, fontweight='bold', va='top')
    fig.text(.055, .912, subtitle, fontsize=10, color=MUTED, va='top')


def panel(ax, letter, title):
    ax.set_title(f'({letter})  {title}', loc='left', pad=13,
                 color=INK, fontweight='bold')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y')
    ax.tick_params(length=3)


def band(ax, x, values, method):
    y = np.array([v['mean'] for v in values])
    ci = np.array([v['ci95'] for v in values])
    ax.fill_between(x, ci[:, 0], ci[:, 1], color=C[method], alpha=.10, lw=0)
    ax.plot(x, y, color=C[method], marker=MARK[method], lw=2.2,
            ms=5.3, markeredgecolor='white', markeredgewidth=.7,
            label=NAMES[method], zorder=3)
    return y


def epsilon_axis(ax):
    ax.set_xlim(1.65, 10.35)
    ax.set_xticks(EPS)
    ax.set_xlabel(r'Noise parameter $\epsilon$', labelpad=8)
    ax.text(0, -.25, 'Stronger noise', transform=ax.transAxes,
            color=MUTED, fontsize=9, va='top')
    ax.text(1, -.25, 'Weaker noise', transform=ax.transAxes,
            color=MUTED, fontsize=9, va='top', ha='right')
    ax.annotate('', xy=(.60, -.273), xytext=(.40, -.273),
                xycoords='axes fraction', annotation_clip=False,
                arrowprops={'arrowstyle': '->', 'color': '#8B98A3', 'lw': .8})


def export(fig, name, pdf):
    fig.savefig(OUT / f'{name}.png', dpi=220, facecolor='white')
    fig.savefig(OUT / f'{name}.pdf', facecolor='white')
    pdf.savefig(fig, facecolor='white')
    plt.close(fig)


def mainline(s, pdf):
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 5.4))
    header(fig, 'Less noise: better image quality, higher average leakage',
           'Laplace noise in all cue regions  |  200 im2gps images  |  Default draw 0  |  GeoRanker')
    fig.subplots_adjust(left=.065, right=.976, top=.76, bottom=.28, wspace=.34)
    q = [uget(s, 'laplace', e, 'ssim_full') for e in EPS]
    l = [lget(s, 'GeoRanker', 'laplace_limit', 'laplace', e, 'pair_mean') for e in EPS]
    panel(axes[0], 'a', 'Image quality recovers')
    y = band(axes[0], EPS, q, 'laplace')
    axes[0].set(ylabel='Whole-image SSIM  ↑', ylim=(.73, .89))
    axes[0].set_yticks([.74, .78, .82, .86])
    epsilon_axis(axes[0])
    for k, align in [(0, 'left'), (-1, 'right')]:
        axes[0].annotate(f'{y[k]:.3f}', (EPS[k], y[k]), xytext=(0, 12),
                         textcoords='offset points', ha=align, fontsize=10,
                         color=C['laplace'], fontweight='bold')
    panel(axes[1], 'b', 'Location leakage rises')
    z = band(axes[1], EPS, l, 'laplace')
    axes[1].set(ylabel=f'Mean-pair mPL  ↓  ({UNIT})', ylim=(.045, .23))
    axes[1].set_yticks([.05, .10, .15, .20])
    epsilon_axis(axes[1])
    for k, align in [(0, 'left'), (-1, 'right')]:
        axes[1].annotate(f'{z[k]:.3f}', (EPS[k], z[k]), xytext=(0, 12),
                         textcoords='offset points', ha=align, fontsize=10,
                         color=C['laplace'], fontweight='bold')
    ax = axes[2]
    panel(ax, 'c', 'The privacy–quality trade-off')
    ax.plot(y, z, '-o', color=C['laplace'], lw=2.2, ms=6,
            markeredgecolor='white', markeredgewidth=.7)
    for k, offset in [(0, (-8, 13)), (2, (12, -9)), (4, (-8, 13))]:
        ax.annotate(rf'$\epsilon={int(EPS[k])}$', (y[k], z[k]),
                    xytext=offset, textcoords='offset points',
                    fontsize=10, color=C['laplace'],
                    ha='right' if k in [0, 4] else 'left')
    ax.set(xlabel='Whole-image SSIM  ↑', ylabel=f'Mean-pair mPL  ↓  ({UNIT})',
           xlim=(.757, .85), ylim=(.045, .23))
    ax.set_xticks([.76, .79, .82, .85])
    ax.set_yticks([.05, .10, .15, .20])
    ax.annotate('', xy=(.835, .071), xytext=(.821, .099),
                arrowprops={'arrowstyle': '->', 'color': MUTED, 'lw': 1.0})
    ax.text(.812, .058, 'Higher quality\nLower leakage', color=MUTED,
            ha='center', fontsize=8.4)
    original = lget(s, 'GeoRanker', 'laplace_limit', 'original', None, 'pair_mean')['mean']
    fig.text(.055, .10,
             f'Original image: SSIM = 1.000, mPL = {original:.3f}.  Quality uses the original as reference; mPL uses the shared Laplace-limit reference.',
             fontsize=9, color=MUTED)
    fig.text(.055, .049,
             'Points: 200-image means. Shading: 95% image-bootstrap CI, conditional on draw 0. Panel (c) shows means; full uncertainty is supplied separately.',
             fontsize=8.3, color=MUTED)
    export(fig, '01_laplace_mainline', pdf)


def quality_comparison(s, pdf):
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.0))
    header(fig, 'How much image quality is preserved?',
           '200 im2gps images  |  Default draw 0  |  SSIM: higher is better  |  MSE: lower is better')
    handles = [Line2D([], [], color=C[m], marker=MARK[m], lw=2.2,
                      label=NAMES[m], ms=5) for m in C]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.97, .892), ncol=2)
    configs = [
        ('ssim_full', 'Whole-image quality', 'SSIM  ↑', (.72, .89)),
        ('ssim_mask', 'Quality inside the protected regions', 'SSIM  ↑', (0, .37)),
        ('mse_full', 'Whole-image distortion', 'MSE  ↓', (0, .037)),
        ('mse_mask', 'Distortion inside the protected regions', 'MSE  ↓', (0, .15)),
    ]
    for letter, ax, (metric, title, ylabel, lim) in zip('abcd', axes.flat, configs):
        panel(ax, letter, title)
        for m in C:
            band(ax, EPS, [uget(s, m, e, metric) for e in EPS], m)
        ax.set(ylabel=ylabel, ylim=lim, xlim=(1.6, 10.4), xticks=EPS)
        if letter in 'cd':
            ax.set_xlabel(r'Noise parameter $\epsilon$  (larger = weaker noise)')
    axes[0, 0].set_yticks([.74, .78, .82, .86])
    axes[0, 1].set_yticks([0, .1, .2, .3])
    fig.subplots_adjust(left=.085, right=.975, top=.795, bottom=.17, wspace=.25, hspace=.44)
    fig.text(.055, .092,
             'Original: SSIM = 1 and MSE = 0. SSIM axes are zoomed to show the noisy-image range; they use different scales.',
             fontsize=8.8, color=MUTED)
    fig.text(.055, .052,
             'Means and 95% image-bootstrap CI. MSE uses RGB / 255. Whole-image scores include the unchanged background.',
             fontsize=8.8, color=MUTED)
    export(fig, '02_quality_comparison', pdf)


def trade_comparison(s, pdf):
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.9))
    header(fig, 'Compare privacy at similar image quality',
           '200 im2gps images  |  Default draw 0  |  GeoRanker  |  Shared Laplace-limit reference')
    handles = [Line2D([], [], color=C[m], marker=MARK[m], lw=2.2,
                      label=NAMES[m], ms=5) for m in C]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.97, .878), ncol=2)
    for ax, metric, letter, title in zip(axes, ['pair_mean', 'pair_max'], 'ab',
                                        ['Average over city pairs', 'Worst city pair in each image']):
        panel(ax, letter, title)
        for m in C:
            x = [uget(s, m, e, 'ssim_full')['mean'] for e in EPS]
            y = [lget(s, 'GeoRanker', 'laplace_limit', m, e, metric)['mean'] for e in EPS]
            ax.plot(x, y, color=C[m], marker=MARK[m], lw=2.2, ms=6,
                    markeredgecolor='white', markeredgewidth=.7)
            for k in [0, 2, 4]:
                offset = (-4, 14) if m == 'laplace' else (8, -19)
                if m == 'laplace' and k == 4:
                    offset = (-24, 9)
                ax.annotate(rf'$\epsilon={int(EPS[k])}$', (x[k], y[k]),
                            xytext=offset, textcoords='offset points', fontsize=9.5,
                            color=C[m], bbox={'facecolor': 'white', 'edgecolor': 'none',
                                             'alpha': .80, 'pad': .8})
        ax.set(xlabel='Whole-image SSIM  ↑', xlim=(.755, .845))
        ax.set_xticks([.76, .78, .80, .82, .84])
        name = 'Mean-pair' if metric == 'pair_mean' else 'Maximum-pair'
        ax.set_ylabel(f'{name} mPL  ↓  ({UNIT})')
        ax.set_ylim((.032, .221) if metric == 'pair_mean' else (11, 50))
        ax.text(.96, .10, 'Better: lower and farther right', transform=ax.transAxes,
                ha='right', fontsize=8.7, color=MUTED)
        original = lget(s, 'GeoRanker', 'laplace_limit', 'original', None, metric)['mean']
        ax.text(0, -.25, f'Original (outside the zoom): SSIM = 1, mPL = {original:.3f}',
                transform=ax.transAxes, fontsize=8.7, color=MUTED)
    fig.subplots_adjust(left=.085, right=.972, top=.73, bottom=.28, wspace=.27)
    fig.text(.055, .095,
             'Each point is one tested ε; lines connect observed means. Equal ε does not imply equal visual quality.',
             fontsize=9, color=MUTED)
    fig.text(.055, .05,
             'Both panels average over 200 images; panel (b) first takes the maximum city pair within each image. Full CIs and alternate references: supplementary/.',
             fontsize=8.2, color=MUTED)
    export(fig, '03_privacy_quality_comparison', pdf)


def examples(urows, s, pdf):
    lookup = {(r['case'], r['mechanism'], r['epsilon']): r for r in urows}
    fig, axes = plt.subplots(3, 4, figsize=(12, 9.7))
    header(fig, 'What the quality scores look like',
           'Three illustrative images  |  Laplace noise in all cue regions  |  Default draw 0')
    cases = ['statue', 'tram', 'stone_column']
    names = ['Statue', 'Tram', 'Stone column']
    cols = [('original', None), ('laplace', 2.), ('laplace', 6.), ('laplace', 10.)]
    titles = ['Original', 'Stronger noise · ε = 2', 'Intermediate · ε = 6', 'Weaker noise · ε = 10']
    for i, (case, name) in enumerate(zip(cases, names)):
        for j, (m, e) in enumerate(cols):
            ax = axes[i, j]
            r = lookup[(case, m, e)]
            with Image.open(r['source_path']) as im:
                ax.imshow(im.convert('RGB'), interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i == 0:
                ax.set_title(titles[j], fontsize=11, pad=10,
                             color=INK if j == 0 else C['laplace'])
            ax.text(.5, -.045, f"SSIM {r['ssim_full']:.3f}  |  Region MSE {r['mse_mask']:.3f}",
                    transform=ax.transAxes, ha='center', va='top', fontsize=8.6, color=MUTED)
            if j == 0:
                ax.text(-.07, .5, name, transform=ax.transAxes, rotation=90,
                        ha='right', va='center', fontsize=11, fontweight='bold')
    fig.subplots_adjust(left=.09, right=.973, top=.83, bottom=.09, hspace=.19, wspace=.10)
    fig.text(.055, .038,
             'SSIM is measured on the whole image; MSE is measured inside the protected masks. Metrics use native saved resolution.',
             fontsize=8.6, color=MUTED)
    export(fig, '04_three_examples', pdf)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names = ['summary.json', 'utility_metrics.jsonl', 'utility_mpl_joined.jsonl',
             'verification.json', 'seed_audit.json', 'computation_summary.json']
    source_hashes = {n: sha(DEFAULT_OUT / n) for n in names}
    verified = read(DEFAULT_OUT / 'verification.json')
    assert verified['complete'] and verified['n_images'] == 200 and verified['draw_indices'] == [0]
    assert sha(DEFAULT_OUT / 'utility_metrics.jsonl') == verified['utility_metrics_sha256']
    s = read(DEFAULT_OUT / 'summary.json')
    assert s['n_images'] == 200 and s['draw_indices'] == [0]
    urows = rows(DEFAULT_OUT / 'utility_metrics.jsonl')
    assert len(urows) == 2600 and {r['draw_index'] for r in urows} == {0}
    for m in C:
        for e in EPS:
            selected = [r for r in urows if r['mechanism'] == m and r['epsilon'] == e]
            assert len(selected) == 200
            for metric in ['ssim_full', 'ssim_mask', 'mse_full', 'mse_mask']:
                assert abs(np.mean([r[metric] for r in selected]) - uget(s, m, e, metric)['mean']) < 1e-12
    with PdfPages(OUT / 'utility_figures_v2.pdf') as pdf:
        mainline(s, pdf)
        quality_comparison(s, pdf)
        trade_comparison(s, pdf)
        examples(urows, s, pdf)
    supp = OUT / 'supplementary'
    supp.mkdir(exist_ok=True)
    for stem in ['02_tradeoff_laplace_reference', '03_tradeoff_uniform_reference',
                 '04_tradeoff_region_mse', '05_attackers_and_references']:
        for ext in ['png', 'pdf']:
            shutil.copy2(DEFAULT_OUT / 'figures' / f'{stem}.{ext}', supp / f'{stem}.{ext}')
    note = '''# Utility figures: clearer presentation, unchanged measurements

原始 im2gps 的 200 张有效图片，默认 draw 0 的视觉保真度测量已经完成。
包含 Laplace 和有限 RGB 指数机制，整图及保护区域的 SSIM、MSE。
未混入备用 draw 1/2；YFCC 不在本轮 utility 结果内。这里没有重新加噪或评分。

## 建议阅读顺序

1. 01_laplace_mainline：汇报主图。ε 增大、噪声减弱时，图像 SSIM 与实测 mPL 同时上升；右图将两者直接对应。
2. 02_quality_comparison：比较两种机制的整图/区域 SSIM、MSE。SSIM 坐标为便于看趋势进行了缩放，原图 SSIM=1 单独写明。
3. 03_privacy_quality_comparison：在相近质量下看泄露，而不是只比较相同 ε。右下方向更好；原图的 SSIM 和 mPL 单独写出。
4. 04_three_examples：雕像、电车、石柱的原图及三档噪声；这些例子不用于选择统计队列。

## 图的口径

- 所有数据点为 200 张图等权均值；无平滑拟合。连线只连接实测参数。
- 单轴 ε 曲线保留 95% image-bootstrap CI。主 trade-off 只显示均值，避免二维误差棒遮盖关系；完整的边际 CI 和另一个参照的结果保留在 supplementary/。
- CI 仅反映固定 draw 0 下图片间的统计不确定性，不是多种子置信度。
- mPL 单位为 nats / 1,000 km；主图攻击者是 GeoRanker，参照统一为 Laplace clipping-limit 图。
- SSIM、MSE 均对照原图，是视觉保真度；MSE 采用 RGB/255。SSIM 不是百分比。
- 区域外保持不变，因此整图 SSIM 会高于保护区域 SSIM。区域 SSIM 是 mask 内中心点的局部窗口平均。
- 图 3 的 maximum-pair mPL 先对每张图取城市对最大值，再对图片取均值。

完整定义、种子信息和数据见 ../REPORT_zh.md 及随包 data/。
复现：python experiments/image_utility/presentation.py。
'''
    (OUT / 'READ_ME_zh.md').write_text(note, encoding='utf8')
    assert source_hashes == {n: sha(DEFAULT_OUT / n) for n in names}, 'Input analysis changed'
    check = {'complete': True, 'images': 200, 'draw_indices': [0],
             'new_measurements': False, 'source_files_unchanged': True,
             'source_sha256': source_hashes, 'script_sha256': sha(__file__),
             'figures': 4, 'png_sha256': {p.name: sha(p) for p in OUT.glob('*.png')},
             'generated_utc': datetime.now(timezone.utc).isoformat()}
    (OUT / 'visualization_check.json').write_text(json.dumps(check, indent=2) + '\n', encoding='utf8')
    with zipfile.ZipFile(OUT / 'utility_visuals_v2_with_data.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file() and p.suffix != '.zip':
                z.write(p, p.relative_to(OUT))
        for n in names + ['REPORT_zh.md']:
            z.write(DEFAULT_OUT / n, 'data/' + n)
        for p in Path(__file__).parent.glob('*.py'):
            z.write(p, 'scripts/' + p.name)
    print(json.dumps(check, indent=2))


if __name__ == '__main__':
    main()
