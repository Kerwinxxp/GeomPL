# attacker_first_20261011：主线

从一张照片到"哪些区域敏感、保护后泄露多少、还剩多少用处"的完整流程。项目总览见仓库根目录的 [HANDOVER.md](../../HANDOVER.md)。

- 代码和结果表：本文件夹
- 大文件（渲染图、打分、日志）：`D:/GeoBayes_runs/attacker_first_20261011/`，下文写作 `RUNS/`
- 统一入口：`./run_mainline.sh select | protect | utility | analyze | figures | all`

每个脚本的 docstring 写了它的定义和运行命令。下面是地图。

## 流程和文件

"解释器"一列：`py` = 系统 `python`；`py312` = uv 的 Python 3.12；`sam` = `cue_extract/.venv/Scripts/python.exe`。

### 第 0 步：照片名单和词表

| 脚本 | 解释器 | 做什么 | 输出 |
|---|---|---|---|
| `vocab.py` | 被导入 | 固定的 100 词词表，分 9 组 | |
| `photos.py` | py | 生成照片名单（222 张，分 4 批加入） | `RUNS/plan.json`，`RUNS/originals/<key>.png` |
| `topup_fetch.py`，`topup_stop.py` | py | 第 4 批的补充规则和停止点（补到 200 张有敏感区域） | `RUNS/topup_candidates.json` |

### 第 1 步：分割（`run_mainline.sh select` 的前半）

| 脚本 | 解释器 | 做什么 | 输出 |
|---|---|---|---|
| `segment.py` | sam | SAM 3 对每个词出掩膜 | `RUNS/masks_raw/<key>.npz` |
| `partition.py` | py | 把掩膜合成一个划分：每个像素只属于一个区域，剩下的归 "other" | `RUNS/partition/<key>.npz` |

### 第 2 步：让攻击模型选敏感区域（`select` 的后半）

| 脚本 | 解释器 | 做什么 | 输出 |
|---|---|---|---|
| `players.py` | py | 区域按 9 个词表组 + other 合并成玩家（每张 3–9 个） | `RUNS/players/<key>.npz` |
| `render_coalitions.py` | py312 | 对每个玩家组合，把不在组合里的区域用 SD 1.5 抹掉重绘（每个 4 次） | `RUNS/render/<key>/` |
| `score_coalitions.py` | py312 | GeoCLIP 对原图和所有重绘图在 215 个候选地点上打分 | `RUNS/scores/<key>.npz` |
| `shapley_groups.py` | py312 | 精确 Shapley：每个玩家在 8 个尺度上贡献的证据；可靠性检验 | `ANALYSIS_groups.md`，`groups_stats.json`，`RUNS/shapley_groups.json` |
| `cue_table.py` | py | 选敏感区域：证据密度在 8 个尺度中至少 5 个高于整图平均 | `cue_table/cue_table.json`，`cue_table/masks/<key>.npz` |

`cue_table.py` 同时是读取接口：`load_table()` 返回有敏感区域的照片，`sensitive_mask(key)` 返回掩膜。后续所有实验都从这里读区域。

### 第 3 步：保护并测量（`protect`）

| 脚本 | 解释器 | 做什么 | 输出 |
|---|---|---|---|
| `corpus_select.py` | py312 | 一次性：选出 GeoCLIP 能定位到 200 km 内的公开照片（loc200，1482 张） | `RUNS/corpus_geoclip_error.npz` |
| `protect_a_render.py --corpus loc200 --all` | py312 | mechanism A：每个敏感区域独立抽诱饵并重绘，9 个 ε × 4 次；另出参考图 R | `RUNS/protect_a_loc200/<key>/{base,ref,rel_e<i>_r<r>}.png`，`meta.json` |
| `protect_a_score.py --corpus loc200` | py312 | GeoCLIP 对原图、R、每张发布图打分 | `RUNS/protect_a_loc200_scores/<key>.npz` |
| `protect_a.sh loc200 --all` | bash | 上面两个脚本依次执行 | `RUNS/protect_a_loc200.log` |

### 第 4 步：效用（`utility`）

| 脚本 | 解释器 | 测什么 | 输出 |
|---|---|---|---|
| `protect_a_content_cost.py` | py312 | PSNR、LPIPS（整图和重绘区域） | `RUNS/protect_a_loc200_content/` |
| `protect_a_captions.py` | py312 | Qwen2-VL 描述，与原图描述的 BERTScore、ROUGE-L | `RUNS/protect_a_loc200_captions/` |
| `protect_a_coarse_utility.py` | py312 | GeoCLIP top-1 在 1/25/200/750/2500 km 内的准确率 | `RUNS/protect_a_loc200_coarse/` |
| `protect_a_utility.py` | py312 | 与原图的 CLIP ViT-H 相似度 | `RUNS/protect_a_loc200_utility/` |

### 第 5 步：结果表（`analyze`）和图（`figures`）

| 脚本 | 解释器 | 输出 |
|---|---|---|
| `protect_a_analyze.py --corpus loc200` | py | `ANALYSIS_protect_a_loc200.md`（**主结果：mPL 随 ε**），`protect_a_loc200_stats.json`，`fig_protect_a_loc200*.png` |
| `protect_a_content_analyze.py` | py | `ANALYSIS_protect_a_loc200_content.md` |
| `protect_a_coarse_analyze.py` | py | `ANALYSIS_protect_a_loc200_coarse.md` |
| `protect_a_utility_analyze.py` | py | `ANALYSIS_protect_a_loc200_utility.md` |
| `protect_a_geo_utility.py` | py | `ANALYSIS_protect_a_loc200_geo_utility.md` |
| `plot_groups.py` | py | `fig_groups.png`，`fig_groups_examples.png` |
| `plot_walkthrough_a.py` | py | `fig_a_walk_1_cues` … `fig_a_walk_5_mpl`（一张照片走完整流程 + mPL 曲线） |
| `viz.py` | py | `fig_partition_*.png`，`fig_star_hits.png`（只看分割） |

## 不属于当前主线的文件

留作记录，结论都写在各自的 `ANALYSIS_*.md` 里。新人不需要运行它们。

| 文件 | 是什么 | 为什么不用 |
|---|---|---|
| `protect_render.py`，`protect_score.py`，`protect_analyze.py`，`protect_model_read.py`，`plot_protect.py`，`plot_walkthrough.py`，`chain_protect.sh` | mechanism A 之前的保护机制 | 从攻击模型读出的 mPL 不随 ε 变化 |
| `learned_attacker.py` | 对每个 ε 学一个信任系数的攻击者 | 违反"攻击模型只有一个且冻结" |
| `fixed_attacker.py`，`check_fixed_by_decoy.py` | 训练一次后冻结的可学习攻击者 | 零结果：mPL 不随 ε 动 |
| `check_floor.py`，`check_residual.py` | 事后检查：旧机制的 mPL 为什么是平的 | 已得出结论并导出了 mechanism A |
| `analyze_vocab.py`，`probe_gap.py`，`VOCAB_REPORT.md` | 词表从 89 词补到 100 词的过程 | 词表已定 |
| `plot_compare_corpus.py` | 全库与 loc200 在 10 张试点照片上的对比 | 已决定采用 loc200 |
| `chain.sh`，`chain_extend.sh`，`chain_extend200.sh`，`chain_topup.sh`，`seg_extend.sh`，`run_loc200.sh`，`run_captions_loc200.sh` | 每批照片当时的运行脚本 | 由 `run_mainline.sh` 取代，保留作运行记录 |
| `results_48/`，`results_100/`，`results_200/` | 每次扩充照片前的结果快照 | 备份，不要删 |
| 带 `_v1` 的文件 | 第一版划分规则下的结果 | 被清理细碎边缘后的划分取代 |

## 关键设定（改动前请想清楚）

| 设定 | 值 | 在哪 |
|---|---|---|
| 候选地点 | 真实地点 + 8 个半径 × 8 个方位 + 150 个锚点 = 215 | `../cue_scale_pilot_20261005/common.py` |
| 温度 | `softmax(分数 / 1.33)` | 各打分和分析脚本 |
| ε 取值 | 0.05, 0.25, 0.5, 1, 2, 3.5, 5, 7.5, 10 | `protect_a_render.py` |
| 每个 ε 的抽样次数 | 4 | `protect_a_render.py` |
| 重绘 | SD 1.5 inpainting + IP-Adapter 0.6，30 步，种子 21 起 | `protect_a_render.py` |
| 敏感区域规则 | 证据密度高于整图平均，8 个尺度中 ≥ 5 个 | `cue_table.py` |

## 这个文件夹依赖的其他文件夹

| 路径 | 用到什么 |
|---|---|
| `../cue_scale_pilot_20261005/common.py` | 公共定义：候选集、距离、环境激活。几乎每个脚本都 `import common as C` |
| `../mpl_eps_expmech/runtime.py` | 环境激活的实现 |
| `../attacker_geoclip/adapter.py` | GeoCLIP 的离线推理封装 |
| `../image_utility/lpips_pilot/_deps/` | lpips 包 |
| `RUNS/../cue_scale_pilot_20261005/` | 前 48 张照片的名单和原图 |
| `RUNS/../gps_control_pilot_20261004/emb.npz` | 公开照片库的图像特征和 GPS |
