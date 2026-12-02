# ① 提取敏感线索

**输入：** 一张照片。**输出：** 线索表 `cue_table/`，记录这张照片的哪些区域是敏感线索。后面所有区块都从这里读区域。

做法分三步：切区域 → 让攻击模型给每类区域打分 → 按规则选出敏感的。

运行：`./run_mainline.sh extract`（在仓库根目录）。大文件在 `D:/GeoBayes_runs/attacker_first_20261011/`，下文写作 `RUNS/`。

"解释器"一列：`py` = 系统 `python`；`py312` = uv 的 Python 3.12；`sam` = `cue_extract/.venv/Scripts/python.exe`。

## 1 切区域

| 脚本 | 解释器 | 做什么 | 输出 |
|---|---|---|---|
| `vocab.py` | 被导入 | 固定的 100 词词表，分 9 组（建筑、植被、天空……） | |
| `segment.py` | sam | SAM 3 对每个词出掩膜 | `RUNS/masks_raw/<key>.npz` |
| `partition.py` | py | 把掩膜合成一个划分：每个像素只属于一个区域，剩下的归 "other" | `RUNS/partition/<key>.npz`，`partition_stats.json` |
| `analyze_vocab.py` | 被导入 | 词表掩膜的工具函数 | |

`segment.py` 还定义了 `RUNS`、`photos()`、`original(key)`，其他脚本都从它导入。

## 2 攻击模型打分

| 脚本 | 解释器 | 做什么 | 输出 |
|---|---|---|---|
| `players.py` | py | 区域按 9 个词表组 + other 合并成"玩家"（每张 3–9 个） | `RUNS/players/<key>.npz` |
| `render_coalitions.py` | py312 | 对每个玩家组合，把不在组合里的区域用 SD 1.5 抹掉重绘（每个 4 次） | `RUNS/render/<key>/` |
| `score_coalitions.py` | py312 | GeoCLIP 对原图和所有重绘图在 215 个候选地点上打分 | `RUNS/scores/<key>.npz` |
| `shapley_groups.py` | py312 | 精确 Shapley：每个玩家在 8 个空间尺度上贡献的证据；测量可靠性检验 | `ANALYSIS_groups.md`，`groups_stats.json`，`RUNS/shapley_groups.json` |

## 3 选敏感线索

| 脚本 | 解释器 | 做什么 | 输出 |
|---|---|---|---|
| `cue_table.py` | py | 规则：证据密度高于整图平均，8 个尺度中至少 5 个满足 | `cue_table/cue_table.json`，`cue_table/masks/<key>.npz` |

`cue_table.py` 同时是读取接口：`load_table()` 返回有敏感线索的照片，`sensitive_mask(key)` 返回掩膜。

## 图

| 脚本 | 解释器 | 输出 |
|---|---|---|
| `plot_groups.py` | py | `fig_groups.png`（哪些类别敏感），`fig_groups_examples.png` |
| `viz.py` | py | `fig_partition_1…4.png`，`fig_star_hits.png`（只看分割效果） |

## 照片名单（已冻结，一般不用跑）

| 脚本 | 做什么 |
|---|---|
| `photos.py` | 生成名单 `RUNS/plan.json`（222 张，分 4 批加入）和 `RUNS/originals/<key>.png`。每次扩充的规则写在文件开头 |
| `topup_fetch.py`，`topup_stop.py` | 第 4 批的补充规则和停止点（补到 200 张有敏感线索为止） |

## 关键设定

| 设定 | 值 | 在哪 |
|---|---|---|
| 候选地点 | 真实地点 + 8 个半径 × 8 个方位 + 150 个固定点 = 215 | `../common/common.py` |
| 温度 | `softmax(分数 / 1.33)` | 各打分和分析脚本 |
| 抹掉区域的方式 | SD 1.5 inpainting，每个组合 4 个种子 | `render_coalitions.py` |
| 选择规则 | 证据密度高于整图平均，8 个尺度中 ≥ 5 个 | `cue_table.py` |

## 结果

222 张照片中 200 张有敏感线索，共 459 条。各类别的敏感比例和可靠性检验见 `ANALYSIS_groups.md`。
