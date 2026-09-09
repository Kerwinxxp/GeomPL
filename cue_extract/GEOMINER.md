# GeoMiner 接入

新增可选前端，不替换原 grounded 路线。方法来自 DoxBench commit `b716724874b4ebb741670883a6ddd8d60ab24651`，授权和改动说明见 `third_party/DoxBench/`。

## 流程

Detector 看图，输出类别和细节；Analyzer 再看同一张图及 Detector 线索，补充线索并输出地址候选。两阶段沿用原方法，输出改成 JSON。第三步是本项目新增的空间适配器，将两份清单映射到具体对象和 SAM 查询。结果仍为 `geo_privacy_cues` + SAM RLE，现有测量读取器可直接使用。

`extraction` 保存原始三阶段响应、模型、来源 ID 和上游版本。Analyzer 增加的线索不会丢失；空间适配遗漏的线索保留为空查询、未定位记录。没有静默回退到普通定位。`source_ids` 仅表示来源，不证明区域覆盖完整；例如复合描述可能只定位到其中一个对象。

## 提取

在含 OpenAI SDK 和 SAM3 的环境中运行：

```powershell
python -m cue_extract.run_extract_sam3 --frontend geominer --src data/subset100_hires.jsonl --ids 158307292_d73d7226ef_73_70323761@N00.jpg --outdir cue_extract/results_geominer_run2 --figdir cue_extract/figures_geominer_run2
```

默认模型沿用 config.yaml；可用 `--detector-model` 和 `--analyzer-model` 分别指定，空间适配器用配置模型。API key 沿用 OPENAI_API_KEY。默认输出为 results_geominer/figures_geominer，与旧结果分开。已有输出检查模型、温度、配置、输入、提示词和阈值；改变设置应使用新目录。早期 smoke 记录冻结在 results_geominer；添加缓存字段后应使用 run2 新目录，旧结果与评分不改写。

当前这台机器的 cue_extract/.venv 启动器指向已失效 Python；已用现存 Python 3.12 和该环境的 site-packages 成功运行。未修改原虚拟环境。其他机器应使用正常的 SAM3 环境，不复制机器特定路径。

## 接入 mPL

下面的命令使用保留的 `data/subset100_hires.jsonl` 和 `data/gallery_v2.json`，读取上面示例生成的独立线索目录。只有存在可用线索记录的图片会进入评分；manifest 的 100 行不表示完成了 100 张图片的 GeoMiner 实验。

```powershell
python -m belief_elicit.run_georanker_sweep --src data/subset100_hires.jsonl --gallery data/gallery_v2.json --merge-km 2.0 --cue-dir cue_extract/results_geominer_run2 --out data/geominer_measurement/sweep.json --dry-run
python -m belief_elicit.run_georanker_sweep --src data/subset100_hires.jsonl --gallery data/gallery_v2.json --merge-km 2.0 --cue-dir cue_extract/results_geominer_run2 --out data/geominer_measurement/sweep.json
python -m belief_elicit.run_georanker_lattice --src data/subset100_hires.jsonl --gallery data/gallery_v2.json --merge-km 2.0 --cue-dir cue_extract/results_geominer_run2 --sweep data/geominer_measurement/sweep.json --out data/geominer_measurement/lattice.json --dry-run
python -m belief_elicit.run_georanker_lattice --src data/subset100_hires.jsonl --gallery data/gallery_v2.json --merge-km 2.0 --cue-dir cue_extract/results_geominer_run2 --sweep data/geominer_measurement/sweep.json --out data/geominer_measurement/lattice.json
```

在 GeoRanker 环境运行。非 dry-run 命令会启动评分；这里仅提供使用方法，清理没有运行它们。新线索目录必须使用独立评分文件。修改掩码、模型或 gallery 后应使用新目录，不要覆盖旧结果。`--src` 是含 image_id 的 JSONL 清单。

此处 mPL 沿用原 sweep 的“原图分布相对干预分布”的平均城市对定义。保存完整子集分布后，可通过现有 dedup/Shapley 流程归因；不完整的 lattice 不能支持所有图片的精确归因。

## 归档内容

独立类别整理脚本、早期 GeoMiner smoke 实验及其评分证据已移入本地回收分支。需要复查历史结果时，按 `docs/research/CLEANUP_AND_RECOVERY.md` 恢复对应文件。当前保留的是线索提取前端与现有 mPL/Shapley 接口。
