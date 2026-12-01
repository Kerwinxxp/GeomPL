# utility_tasks_20261019：下游任务效用

**问题。** 别人拿到保护后的发布图去做别的任务（认场景、检测物体、回答属性问题），得到的答案还和在原图上一样吗？

项目总览见 [HANDOVER.md](../../HANDOVER.md)。本实验读主线（[attacker_first_20261011](../attacker_first_20261011/README.md)）loc200 的发布图，所以要在主线跑完后运行。

- 代码和结果表：本文件夹
- 大文件：`D:/GeoBayes_runs/utility_tasks_20261019/`（`scene/`，`objects/`，`attributes/`，`references/`）
- 所有脚本都用 uv 的 Python 3.12 运行

## 怎么衡量

im2gps3k 没有这些任务的标注，所以把**任务在原图上的输出当作标准答案**，发布图的效用 = 它的输出与原图输出的一致率（原图 = 100%）。这衡量的是"答案有没有被保护改掉"，不是"答案对不对"。

每张照片 38 张图：原图、参考图 R、36 张发布图（9 个 ε × 4 次）。200 张照片共 7600 张图。

| 任务 | 模型 | 一致率怎么算 |
|---|---|---|
| scene 场景 | CLIP ViT-L/14 零样本，Places365 的 365 类 | top-1 标签相同；top-5 重合；室内/室外相同 |
| objects 物体 | Grounding DINO base，COCO 80 类 | 检测框 F1（重绘区域内、外分开算）；出现的类别 F1；人数分档 |
| attributes 属性 | Qwen2-VL-7B，6 个选择题（室内外、时段、天气、季节、人物、主体） | 答案相同 |

精确定义（提示词、阈值、分辨率）都在 `tasks.py` 和 `analyze.py` 的 docstring 里，在出任何数字之前写定。

## 怎么跑

| 命令 | 设备 | 做什么 | 耗时 |
|---|---|---|---|
| `./run.sh` | GPU | 三个任务跑完 200 张照片，然后 `analyze.py` | 约 3 小时 |
| `./run_references.sh` | GPU | 两个对照发布图上的全部效用指标，然后 `analyze_references.py` | 约 40 分钟 |
| `<py312> gray_mpl.py` | GPU | 两个对照发布图的 mPL | 未单独计时 |
| `<py312> analyze.py` | CPU | 重新算表 | 几分钟 |
| `<py312> plot_all_utility.py`，`plot_utility_table.py` | CPU | 汇总图 | 几分钟 |

`tasks.py` 可续跑：`<py312> tasks.py scene|objects|attributes [--limit N] [--keys k1,k2]`。

Places365 的两个标签文件放在 `D:/GeoBayes_runs/utility_tasks_20261019/places365/`。

## 文件地图

| 脚本 | 输出 | 内容 |
|---|---|---|
| `tasks.py` | `RUNS/<task>/<key>.npz` 或 `.json` | 三个任务在所有图上的原始输出 |
| `analyze.py` | `ANALYSIS_utility_tasks.md`，`utility_tasks_stats.json`，`fig_utility_tasks` | 一致率随 ε |
| `references.py make\|sc\|gr` | `RUNS/references/` | 两个对照：**gray-out**（敏感区域涂灰，即直接删掉）和 **JPEG 90**（原图重压缩，即基本不动） |
| `analyze_references.py` | `ANALYSIS_references.md`，`fig_references` | mechanism A 与两个对照并排 |
| `gray_mpl.py` | `ANALYSIS_gray_mpl.md`，`fig_gray_mpl` | 两个对照的 mPL |
| `plot_all_utility.py` | `fig_all_utility` | 所有效用指标随 ε 的总览图 |
| `plot_utility_table.py` | `fig_utility_table` | 汇总表画成图 |

## 结论

见 `ANALYSIS_utility_tasks.md` 的 Summary 表。

- 多数任务的一致率在 ε 从 0.05 到 10 之间几乎不变，例如场景 top-1 约 26–29%，室内/室外约 85%。原因是 mechanism A 在每个 ε 都把敏感区域整块重绘，重绘内容与原图的相似度不随 ε 变化。
- 随 ε 明显上升的有：位置任务（750 km 内 26.6% → 39.5%，2500 km 内 46.8% → 63.9%），以及两个属性问题（人物 +8.2 个百分点，主体 +9.2）。
- 重绘区域内的物体几乎都保不住（检测框 F1 约 5%），区域外的保留约 57%。
