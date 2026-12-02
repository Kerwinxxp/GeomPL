# ③ 计算 mPL

**输入：** 发布图和参考图 R（区块 ②）。**输出：** 每张照片、每个 ε 的泄露量 mPL。**这是论文的主结果。**

做法：

1. GeoCLIP 给原图、参考图 R 和每张发布图在 215 个候选地点上打分，得到信念 `q = softmax(分数 / 1.33)`。
2. 每个地点的证据：`F(c) = log q_发布图(c) − log q_R(c)`。
3. mPL：对所有地点对取 `|F(a) − F(b)| / 距离(a, b)`，报告平均值和最大值，单位 nats/1000 km。

运行：`./run_mainline.sh mpl`（GPU 打分），`./run_mainline.sh tables`（CPU 出表和图）。`RUNS/` = `D:/GeoBayes_runs/attacker_first_20261011/`。

| 脚本 | 解释器 | 做什么 | 输出 |
|---|---|---|---|
| `protect_a_score.py --corpus loc200` | uv Python 3.12 | GeoCLIP 打分 | `RUNS/protect_a_loc200_scores/<key>.npz` |
| `protect_a_analyze.py --corpus loc200` | 系统 python | 由打分算 mPL，对照片汇总 | `ANALYSIS_protect_a_loc200.md`，`protect_a_loc200_stats.json`，`fig_protect_a_loc200*.png` |
| `plot_walkthrough_a.py` | 系统 python | 一张照片走完 ①②③ 的示意图，最后一张是 mPL 曲线 | `fig_a_walk_1_cues` … `fig_a_walk_5_mpl` |
| `protect_model_read.py` | 被导入 | mPL 读出的工具函数 | |

## 结果

200 张照片，对地点对取平均，对照片取中位数：

| ε | 0.05 | 0.5 | 1 | 2 | 5 | 10 | 不保护 |
|---|---|---|---|---|---|---|---|
| mPL | 0.49 | 1.51 | 1.91 | 2.07 | 2.68 | 2.75 | 4.54 |

完整的表（含四分位、最大值口径）在 `ANALYSIS_protect_a_loc200.md`。

mPL ≤ ε 不是验收标准：这里是测量并与 ε 对比，不是证明上界。
