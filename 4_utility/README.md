# ④ 效用评估

**输入：** 发布图（区块 ②）。**输出：** 发布图与原图差多少、还能做什么。

分两部分：本文件夹里的图像层面指标，和 `downstream_tasks/` 里的下游任务。

## 图像层面（本文件夹）

运行：`./run_mainline.sh utility`（GPU 测量），`./run_mainline.sh tables`（CPU 出表）。`RUNS/` = `D:/GeoBayes_runs/attacker_first_20261011/`。

| 测什么 | 测量脚本（uv Python 3.12） | 出表脚本（系统 python） | 结果 |
|---|---|---|---|
| PSNR、LPIPS（整图和重绘区域） | `protect_a_content_cost.py` | `protect_a_content_analyze.py` | `ANALYSIS_protect_a_loc200_content.md` |
| Qwen2-VL 的图像描述与原图描述的一致性（BERTScore、ROUGE-L） | `protect_a_captions.py` | 同上 | 同上 |
| GeoCLIP top-1 落在 1/25/200/750/2500 km 内的比例 | `protect_a_coarse_utility.py` | `protect_a_coarse_analyze.py` | `ANALYSIS_protect_a_loc200_coarse.md` |
| 与原图的 CLIP ViT-H 相似度 | `protect_a_utility.py` | `protect_a_utility_analyze.py` | `ANALYSIS_protect_a_loc200_utility.md` |
| 诱饵离真实地点多远 | （不需要测量） | `protect_a_geo_utility.py` | `ANALYSIS_protect_a_loc200_geo_utility.md` |

测量结果存在 `RUNS/protect_a_loc200_{content,captions,coarse,utility}/`。

## 下游任务（`downstream_tasks/`）

别人拿发布图去认场景、检测物体、回答属性问题，答案还和在原图上一样吗？见 [downstream_tasks/README.md](downstream_tasks/README.md)。

## 结论

- 图像层面的相似度几乎不随 ε 变（PSNR 约 14 dB）。原因是每个 ε 都把敏感区域整块重绘。
- 随 ε 明显上升的是与位置有关的效用（例如能否认出国家、大洲）。
- **这是项目目前没有解决的问题：** 保护强度变了，照片内容的保留程度却没有跟着变。
