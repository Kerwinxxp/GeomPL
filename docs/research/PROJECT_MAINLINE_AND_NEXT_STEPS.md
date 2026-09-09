# 当前主线（2026-09-09）

保留的最小实验链：图片 → 线索及 mask → 原图和线索子集遮挡图的 GeoRanker 概率分布 → mPL → Shapley。
保留原有数据集、YFCC4K、DoxBench，以及原始概率、mask、gallery、去重映射和归因结果。

研究对象是观察证据所引起的 belief shift。历史 sweep/lattice 使用候选对平均 mPL，
独立的最大候选对实现位于 belief_elicit/risk.py。此次清理不改变二者，也不覆盖历史数值。
精确 Shapley 需要完整的子集 lattice。

长期目标仍然是研究最大 posterior leakage 与 metric-DP 机制 epsilon 的关系。
当前尚未建立像素/文字扰动域到城市秘密域的完整保证，模型概率也仍是经验估计。
训练、额外指标、保护机制、属性汇总等尝试已从活动实验目录归档。

下一步优先共同确认最大 mPL 的数学定义、prior/posterior 的具体含义及零概率处理，
再用已有完整概率离线重算一个小样本，并另存结果与历史均值比较。
在该定义确认前，不启动新的训练或保护实验。

归档和取回方式见 [CLEANUP_AND_RECOVERY.md](CLEANUP_AND_RECOVERY.md)。
