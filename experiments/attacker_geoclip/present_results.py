"""Concise handoff and unchanged-budget plots from certified GeoCLIP results."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RUN = Path(__file__).resolve().parent / 'runs/effective200_seed0_20260917'


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def main():
    s = read(RUN / 'analysis/summary.json')
    a = read(RUN / 'audit/input_equivalence.json')
    done = read(RUN / 'analysis/completion.json')
    assert s['images'] == 200 and s['draw_indices'] == [0] and done['complete']
    assert a['complete'] and a['geoclip_exposures_compared'] == 2600
    ref = 'laplace_limit'
    eps = [2., 4., 6., 8., 10.]
    budgets = [.1, .2, .3, .4, .5]

    def cohort(arm, e, metric='pair_mean'):
        return next(r for r in s['cohort'] if r['reference'] == ref and
                    r['mechanism'] == arm and r['epsilon'] == e and r['metric'] == metric)

    def pvr(arm, e, b):
        return next(r['ratio'] * 100 for r in s['pvr'] if r['reference'] == ref and
                    r['mechanism'] == arm and r['epsilon'] == e and
                    r['metric'] == 'pair_mean' and r['budget'] == b)

    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix', 'font.size': 10, 'axes.spines.top': False,
        'axes.spines.right': False, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5))
    fig.subplots_adjust(left=.09, right=.98, top=.82, bottom=.13, hspace=.55, wspace=.28)
    colors = ['#AD3D49', '#DC8741', '#999842', '#258989', '#496EA1']
    for row, arm in enumerate(['laplace', 'exponential']):
        left, right = axes[row]
        for b, color in zip(budgets, colors):
            left.plot(eps, [pvr(arm, e, b) for e in eps], 'o-', color=color,
                      markersize=3.5, linewidth=1.5, label=f'B = {b:.1f}')
        right.plot(budgets, [pvr('original', None, b) for b in budgets], 'o--',
                   color='#7E858C', label='Original', markersize=3.5)
        for e, color in [(10., '#C57847'), (6., '#6B98A1'), (2., '#137F8A')]:
            right.plot(budgets, [pvr(arm, e, b) for b in budgets], 'o-',
                       color=color, label=rf'$\varepsilon$ = {e:g}', markersize=3.5)
        left.set_title(arm.capitalize() + ': vary noise parameter', loc='left', fontsize=11)
        right.set_title(arm.capitalize() + ': vary budget', loc='left', fontsize=11)
        left.set_xlabel(r'Noise parameter $\varepsilon$'); left.set_xticks(eps)
        right.set_xlabel('Budget B (nats / 1,000 km)'); right.set_xticks(budgets)
        for ax in [left, right]:
            ax.set_ylim(-2, 102); ax.set_yticks([0, 20, 40, 60, 80, 100])
            ax.set_ylabel('Budget-violation ratio (%)'); ax.grid(axis='y', color='#E6E9EC')
    fig.suptitle('GeoCLIP | mean-pair mPL | 200 images, one noise draw', y=.995, fontsize=13)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=5, frameon=False,
               loc='upper center', bbox_to_anchor=(.5, .95), fontsize=9)
    axes[0, 1].legend(loc='lower left', fontsize=9, frameon=False)
    fig.text(.5, .025, 'Shared Laplace-limit reference. Violation = mPL > B. Larger epsilon = weaker noise.\n'
             'B is unchanged from GeoRanker; native model confidence scales differ.', ha='center', fontsize=9)
    for ext in ['png', 'svg', 'pdf']:
        fig.savefig(RUN / 'analysis' / ('geoclip_budget_violations.' + ext), dpi=220, bbox_inches='tight')
    plt.close(fig)

    lines = ['# GeoCLIP：只更换攻击模型的复现实验', '',
        '已完成 im2gps3k 的 200 张有效图片、全部线索共同加噪、1 个随机种子（draw 0）。'
        '共重新评分 2,600 个图片版本，计算 5,200 条 mPL 记录。', '',
        '## 保持一致的设置', '',
        '同一批原图、线索、union mask、加噪图片、种子、ε=2/4/6/8/10、参照图片、132 个城市标签、'
        '131 个合并坐标点和 8,515 个无序位置对；同一 mPL 公式和 B=0.1–0.5。'
        '两种参照图的概率分布也由 GeoCLIP 重新计算。', '',
        '全部 2,600 个输入均通过逐字节核对：原文件、缩放后的 RGB 和 JPEG90 传输内容与 GeoRanker 一致。'
        'GeoCLIP 使用自身的 224 像素缩放、中心裁剪和归一化，这是更换攻击模型所包含的原生预处理。'
        '没有重新生成图片、训练模型或拟合温度。额外 softmax 温度仍为 1，保留模型原生的 learned logit scale。', '',
        '## 主要结果', '',
        '以下统一使用同一张 Laplace 极强噪声图作为参照；数值均为 200 张图片的平均，单位为 nats / 1,000 km。'
        '“最大对”先在每张图片的位置对中取最大值，再跨图片求平均。', '',
        '| 统计量 | 原图 | Laplace ε=2 | Laplace ε=10 | 指数机制 ε=2 | 指数机制 ε=10 |',
        '|---|---:|---:|---:|---:|---:|']
    for metric, label in [('pair_mean', '平均对 mPL'), ('pair_max', '最大对 mPL 的跨图平均')]:
        cells = [cohort(arm, e, metric)['mean'] for arm, e in
                 [('original', None), ('laplace', 2.), ('laplace', 10.), ('exponential', 2.), ('exponential', 10.)]]
        lines.append('| ' + label + ' | ' + ' | '.join(f'{v:.4f}' for v in cells) + ' |')
    lines += ['', '- 两种机制、两种参照、两种 mPL 统计量的跨图均值，都在 ε=2→4→6→8→10 上递增。',
        '- ε=2 时，Laplace 的平均对 mPL 降低 46.1%，最大对统计量的跨图均值降低 51.4%；'
        '相应下降图片数为 199/200 和 182/200。配对图片 bootstrap 的相对降幅 95% 区间分别为 '
        '[43.8%, 48.4%] 和 [48.0%, 54.9%]。',
        '- ε=2 时，指数机制的平均对 mPL 降低 62.6%，200/200 张图片下降。'
        '本轮同 ε 下指数机制的跨图 mPL 均值低于 Laplace，两个参照下方向一致；这不是同失真程度的比较。',
        '- 单张图不保证单调：Laplace 平均对为 141/200 张全程非递减，最大对为 72/200。',
        '- GeoRanker 与 GeoCLIP 的 Laplace 平均对降幅在 ε=2 时分别为 63.7% 和 46.1%；'
        'ε=10 时分别为 21.6% 和 5.3%。保护方向得到复现，但幅度依赖攻击者。', '',
        '![GeoCLIP mPL 曲线](main_curves.png)', '',
        '![攻击模型对照](attacker_relative_reductions.png)', '',
        '## 预算超标率', '',
        '沿用固定阈值 B；超标率为 200 张图中 mPL > B 的比例。以下使用平均对 mPL，阈值不重新调节。', '',
        '| B | 原图 | Laplace ε=2 | Laplace ε=10 | 指数机制 ε=2 | 指数机制 ε=10 |',
        '|---|---:|---:|---:|---:|---:|']
    for b in budgets:
        cells = [pvr(arm, e, b) for arm, e in [('original', None), ('laplace', 2.),
                  ('laplace', 10.), ('exponential', 2.), ('exponential', 10.)]]
        lines.append(f'| {b:.1f} | ' + ' | '.join(f'{v:.1f}%' for v in cells) + ' |')
    crop = a['native_crop_geometric_proxy']['summary']
    lines += ['', '![预算超标率](geoclip_budget_violations.png)', '',
        '## 解释边界与下一步', '',
        '这支持“对同一批线索加噪能降低两个不同攻击模型测得的 belief shift”。'
        'mPL 的绝对量级和固定 B 下的超标率仍然依赖模型输出尺度，不能直接作为两个攻击者强弱的排名。'
        '本轮只包含一个噪声种子；bootstrap 区间描述图片间不确定性。', '',
        f'GeoCLIP 中心裁剪的几何检查：{crop["images_with_any_crop_loss"]}/200 张裁去部分保护区域，'
        f'保护区域保留比例中位数为 {crop["retained_fraction_median"]:.1%}；没有一张图的全部保护区域消失。'
        '这是二值 mask 的几何近似，不代表真实信息量。未据此剔除图片。', '',
        '建议下一步把同一个 GeoCLIP 攻击者用于已有 YFCC 图片，以检验该结论是否同时跨数据集成立；'
        '继续保留全部已有参数、图片和参照。当前额外两个指数机制种子保持暂停。', '',
        '数据入口：summary.json（全部均值、置信区间、超标率、逐图结果）；metrics.jsonl（5,200 条 mPL）；'
        '../scoring/index.json（2,600 份新后验）；../audit/input_equivalence.json（全量输入核对）；'
        '../audit/attacker_sanity.json（原图上的模型基本区分能力，仅作检查）。', '']
    (RUN / 'analysis/RESULTS_zh.md').write_text('\n'.join(lines), encoding='utf-8')
    print('Saved RESULTS_zh.md and geoclip_budget_violations.png/svg/pdf')


if __name__ == '__main__':
    main()
