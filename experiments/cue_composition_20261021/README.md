# cue_composition_20261021：线索组合

**问题。** 一张照片有 2–5 条敏感线索。每条线索单独释放时的泄露 L_k，和所有线索一起释放时的泄露 L_all，是什么关系？相加，还是取最强？

项目总览见 [HANDOVER.md](../../HANDOVER.md)。本实验读主线（[attacker_first_20261011](../attacker_first_20261011/README.md)）的发布图和敏感区域表，所以要在主线跑完后运行。

- 代码和结果表：本文件夹
- 大文件：`D:/GeoBayes_runs/cue_composition_20261021/`（`<key>/single_e<i>_r<r>_c<k>.png`，`scores/<key>.npz`）
- 所有脚本都用 uv 的 Python 3.12 运行，下文写作 `py312`

## 怎么跑

**GPU 部分**（已全部完成，150 张照片；一般不需要重跑）：

| 命令 | 做什么 | 耗时 |
|---|---|---|
| `./run_stage1.sh` | 65 张两线索照片的"单线索发布图"：只有线索 k 用它的诱饵重绘，其余线索按参考图 R 处理；然后 GeoCLIP 打分、分析 | 约 4 小时 |
| `./run_stage2.sh` | 85 张 3–5 条线索的照片，同上 | 约 12 小时 |
| `./run_extra.sh` | 6 张示例照片从 4 次抽样加到 10 次（只给逐照片图用） | 未单独计时 |

单线索发布图与主线完整发布图用同一批诱饵、种子和重绘顺序，所以两者可以逐次配对比较。

**CPU 部分**（可随时重跑，输出文件名见下表；`fit_composition.py` 因 1000 次 bootstrap 约需 18 分钟，`bayes_composition.py` 约 2 分钟，画图脚本更快）：

```bash
PY="$HOME/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe"
"$PY" fit_composition.py
"$PY" bayes_composition.py
"$PY" plot_fit_simple.py
"$PY" plot_group_weights.py
```

## 文件地图

按提问的先后顺序。最终结论在最后三行，前面是得到它的过程。

| 脚本 | 问题 | 输出 | 结论 |
|---|---|---|---|
| `render_single.py`，`score.py` | 生成并打分单线索发布图 | `RUNS/` | |
| `analyze.py` | 两条线索的证据场相加吗（F_all 对 F_1 + F_2 回归） | `ANALYSIS_stage1.md`，`fig_stage1` | 略低于相加：斜率约 0.8，不随 ε 变 |
| `plot_mpl_lines.py` | 单线索和两线索的 mPL 画在一起 | `fig_stage1_mpl` | |
| `analyze_original.py` | 原图的真实线索相加吗 | `ANALYSIS_original.md`，`fig_original` | 同样低于相加 |
| `analyze_stage2.py` | 线索越多，偏离相加越大吗 | `ANALYSIS_stage2.md`，`fig_stage2` | 是，斜率随线索数下降 |
| `reliability.py` | 低于相加是不是测量噪声造成的 | `ANALYSIS_reliability.md` | 不是，修正后结论不变 |
| `shapley_composition.py` | 用 Shapley 的交互项怎么看 | `ANALYSIS_shapley.md`，`fig_shapley` | |
| `plot_per_photo.py`，`render_extra.py`，`analyze_all_photos.py` | 逐张照片看：单线索与全部线索的 mPL | `fig_per_photo`，`ANALYSIS_all_photos.md` | |
| `summary_figure.py` | 以上的汇总图 | `fig_summary` | |
| **`fit_composition.py`** | **拟合组合律 L_all = c·(Σ L_k^p)^(1/p)** | `ANALYSIS_fit.md`，`fit_stats.json`，`fig_fit` | **p = 4.85 [4.16, 5.74]：整图泄露 ≈ 最强单线索** |
| `plot_fit_simple.py` | 上一条的简化图 | `fig_fit_simple` | |
| `plot_group_weights.py`，`plot_group_weights_whole.py` | 按线索类别给权重有用吗 | `fig_group_weights`，`fig_group_weights_whole`，`group_weights.json` | 没用：各类权重挤在 0.5–0.7，区间重叠 |
| `nnls_check.py` | 换成原始尺度的非负最小二乘，结论变吗 | `nnls_check.json` | 不变 |
| **`bayes_composition.py`** | **换一种读法：逐线索读出，再把对数后验相加** | `ANALYSIS_bayes.md`，`bayes_stats.json`，`fig_bayes` | **L_B ≈ 0.79·Σ L_k，p = 1.51 [1.45, 1.57]** |

`REPORT_section_composition.md` 是给导师周报写的中文小结。

## 两种读法（这个实验的核心）

同一个冻结的 GeoCLIP，同一批单线索发布图，"所有线索一起的泄露"有两种测法：

| | 整图读出 L_all | 贝叶斯合并 L_B |
|---|---|---|
| 做法 | 把含全部线索的发布图整张交给 GeoCLIP | GeoCLIP 只看每条线索单独的图，得到 F_k；我们把它们相加 F_B = F_1 + F_2 + …，再算 mPL |
| 结果 | ≈ 最强单线索（p ≈ 4.9） | ≈ 0.79 × 各线索之和（p ≈ 1.5） |
| 偏向 | 低估：GeoCLIP 把整图压成一个归一化向量，弱线索被强线索挤掉 | 高估：假设线索独立，而真实线索有冗余 |

真实的信息量在两者之间。贝叶斯合并在证据层面按定义相加，所以它"接近线性"有一部分来自合并规则本身；数据给出的经验事实是各线索证据方向的一致度稳定在 0.8 左右。

**对保护的含义：** 只压最强的一条线索，对会综合证据的攻击者不够。

**尚未决定：** 贝叶斯合并改变了攻击者的组合规则，是否写进论文主线由项目负责人决定。

## 拟合是怎么做的

- 数据：150 张照片 × 9 个 ε × 4 次抽样 = 5400 行。每行有各条线索的 L_k 和 L_all。
- 模型：M0 直接相加；M1 `a·Σ L_k`；M2 `b·max L_k`；M3 `c·(Σ L_k^p)^(1/p)`；M4 按类别加权 `Σ α_类别·L_k`；M5 类别权重放进 p-范数 `(Σ α_类别·L_k^p)^(1/p)`。
- 损失：`(log 预测 − log 实测)²`，因为 mPL 跨几个数量级。
- 评估：按照片分 5 折交叉验证（同一张照片的 36 行不能同时出现在训练和测试里），报告留出 R²。
- 区间：按照片有放回重抽 1000 次。

## 写新脚本时注意

`import fit_composition`（或 `render_single`、`plot_per_photo`）必须写在 `import numpy` **之前**，因为它负责把虚拟环境挂进来。运行时不要加 `python -I`。
