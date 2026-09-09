# 图像地理定位隐私：近三年顶会研究

研究日期：2026-09-05　｜　面向 GeoBayes 项目研究设计

## 核心结论

已经存在直接修改公开照片、降低图像定位能力的顶会方法，最应优先比较的是 GeoShield（AAAI 2026）和 VPR-Cloak（ICCV 2025）。它们采用对抗扰动，均未提供 DP / metric DP 的位置不可区分保证。[GeoShield 正式出版记录](https://ojs.aaai.org/index.php/AAAI/article/view/40877)；[VPR-Cloak 正式出版记录](https://openaccess.thecvf.com/content/ICCV2025/html/Dong_VPR-Cloak_A_First_Look_at_Privacy_Cloak_Against_Visual_Place_ICCV_2025_paper.html)。

本轮尚未核实到同时满足「近期顶会、发布可分享的自然照片、专门隐藏拍摄位置、给出位置语义的 DP / mDP 保证」四个条件的论文。这是有范围的检索结论，不是不存在此类工作的证明，也不能直接用作首创声明。

图像 DP 文献并不缺，但其秘密和输出往往不同：保护特征免于反演、保护像素取值、保护训练记录，都不自动等于隐藏照片位置。项目应分别陈述「表示上的形式保证」和「位置上的经验保护效果」。

## 优先阅读清单

| 文献 | 正式发表 | 与项目的关系 |
| --- | --- | --- |
| GeoShield | AAAI 2026 主会 | 最接近：地理线索区域＋对抗扰动 |
| VPR-Cloak | ICCV 2025 主会 | 直接防御检索式地点识别 |
| Granular Privacy Control | EMNLP 2024 主会 | 位置披露粒度与对话审核 |
| Mission: Impossible | PoPETs 2025(4) | 定位攻击；DP 仅作讨论 |
| Doxing via the Lens | ICLR 2026 主会 | 线索推理、攻击与防御实验 |
| Contextual Integrity in Location Disclosure | ICLR 2026 主会 | 用户期望的披露粒度基准 |
| LDP-Feat | ICCV 2023 主会 | 描述子 LDP；定位是要保留的效用 |
| Posthoc privacy guarantees | NeurIPS 2023 主会 | 编码器敏感度、私有测试与发布 |
| FedXDS | ICCV 2025 主会 | 归因选像素＋含噪表示共享 |
| LDP-Slicing | CVPR 2026 主会 | 逐像素 LDP、输出图片 |

逐篇完整标题、方法与来源见后续页。PoPETs 是期刊式出版、对应 PETS 社区；此处明确保留其出版类型。

范围采用 2023–2025 三个完整年度，另列截至研究日期可核实的 2026 年工作。会议筛查覆盖安全隐私、视觉和机器学习 / NLP 主要会议；旧工作、期刊、workshop 与预印本单独标注。

---PAGE---

# 直接修改照片的两篇关键基线

## GeoShield：地理线索引导的对抗扰动

完整标题：GeoShield: Safeguarding Geolocation Privacy from Vision-Language Models via Adversarial Perturbations。Xinwei Liu 等；AAAI 2026，40(42)，35653–35661；正式出版日期 2026-03-14。2025 是预印本年份。[AAAI 出版页](https://ojs.aaai.org/index.php/AAAI/article/view/40877)；[正式全文](https://ojs.aaai.org/index.php/AAAI/article/download/40877/44838)。

输入是原图，目标秘密是可推断的位置。方法让 VLM 生成去除显式地理信息的通用描述，以文本嵌入近似非地理成分；用原图特征减去该成分，近似地理特征。同时，VLM 提出地理暴露对象，检测 / 分割工具定位区域。在替代视觉编码器上联合优化全局与局部特征，输出加了对抗扰动的图片。

论文配置采用 640×640、L∞ 幅度 8/255、步长 1/255、200 次迭代。正式表 1 中，Street View 上 GPT-4o 的 25 km 命中率从 17.7% 降至 2.9%，Gemini-2.5 则从 21.9% 降至 13.0%，说明保护效果明显依赖攻击者。这里的 ε 表示像素扰动幅度，不是 DP 预算。[正式结果表 1](https://ojs.aaai.org/index.php/AAAI/article/download/40877/44838)。

研究判断：它已经覆盖「VLM 找线索＋区域定位＋扰动」这一结构。GeoBayes 的潜在差异应落在可测量的线索贡献、联合选择和残余泄露，而非仅仅声称找到敏感对象。所谓非地理描述也可能保留隐含地理信息，不能将这种近似分解当作秘密与非秘密的严格分离。

复现检查：作者代码中的描述函数仍有占位实现，区域输入可缺省；必须实际接入描述和区域模块、统一迭代配置，再称完整基线。[作者代码与 README](https://github.com/thinwayliu/Geoshield)。

## VPR-Cloak：防止照片被匹配到地点

完整标题：VPR-Cloak: A First Look at Privacy Cloak Against Visual Place Recognition。Shuting Dong 等；ICCV 2025 主会，7197–7208。[正式全文](https://openaccess.thecvf.com/content/ICCV2025/papers/Dong_VPR-Cloak_A_First_Look_at_Privacy_Cloak_Against_Visual_Place_ICCV_2025_paper.pdf)。

输入原图及检索得到的正参考图片。ViT 显著先验引导 SAP-PO 空间扰动，再通过 DCT 高频优化和逆变换输出保护图。其核心是改变地点检索特征，同时控制视觉变化；显著图是优化依据，不是 mDP 的输入域。

论文在 PITTS30K、MSLS、NORDLAND 以及多个 VPR 模型上测试，并展示 Google / Bing 检索案例；报告画质与运行成本。商业检索案例不能外推成所有商业 VLM 的总体防护率。没有 DP 定理。[CVF 记录](https://openaccess.thecvf.com/content/ICCV2025/html/Dong_VPR-Cloak_A_First_Look_at_Privacy_Cloak_Against_Visual_Place_ICCV_2025_paper.html)。

项目用途：补齐检索式攻击者。仅在 GeoRanker 上降低 mPL，不能说明面对参考图库匹配时同样安全。

---PAGE---

# 攻击与披露控制：决定我们如何评估

## Granular Privacy Control for Geolocation with Vision Language Models

Ethan Mendes 等；EMNLP 2024 主会，17240–17292。GPTGeoChat 包含 1,000 组图像定位对话。输入「图像＋对话＋允许粒度」，审核器输出是否标记当前回复；粒度包括国家、城市、社区、地点名称、GPS。评测对既有对话做标记，不实际删除消息，也不生成净化图片。[正式记录](https://aclanthology.org/2024.emnlp-main.957/)；[全文 §5](https://arxiv.org/html/2407.04952v2)。

启发：保护目标可以是「不暴露比城市更细的信息」。但这一平台端审核机制无法约束拿到公开图片的任意第三方。

## Mission: Impossible - Image Based Geolocation with Large Vision Language Models

Yi Liu 等；PoPETs 2025(4)，410–428。Ethan 组织视觉线索和推理以改善定位；论文报告 GeolocationHub 上 1 km 命中率 28.7%、25 km 命中率 59.2%。这些是该数据和协议下的攻击结果。[正式全文](https://petsymposium.org/popets/2025/popets-2025-0137.pdf)。

特别核验：附录 H 提出 DP 训练和上传过滤作为可能防御，未实现位置 DP 图像发布机制。训练记录隐私也不能自动阻止模型对新照片进行地理推断。检索到关键词「Differential Privacy」不等于找到了可复现的 DP 防护方法。

## Doxing via the Lens: Revealing Location-related Privacy Leakage on Multi-modal Large Reasoning Models

Weidi Luo 等；ICLR 2026 主会。DoxBench 有 500 张图，GeoMiner 分为线索提取与分析两个阶段；另测试局部模糊、对抗噪声、提示防御及高斯噪声。[ICLR 正式记录](https://iclr.cc/virtual/2026/poster/10006914)；[全文及附录 J](https://arxiv.org/html/2504.19373v4)。

附录的对抗噪声实验只用 5 张图，不能据其结果推出普遍保护。普通高斯噪声实验没有给出敏感度校准与 DP 定理。文中案例提示：某条线索受损后，攻击者仍可能转向其他线索；因此应测试处理后的重新推理，而非只比较原始解释。

## Do Vision-Language Models Respect Contextual Integrity in Location Disclosure?

Ruixin Yang 等；ICLR 2026 主会。VLM-GeoPrivacy 包含 1,200 张图，评估 14 种 VLM 对情境、分享意图与允许披露粒度的判断。输出是隐私判断或位置回答，不是保护图片。[ICLR 正式记录](https://iclr.cc/virtual/2026/poster/10011402)；[作者正式全文](https://sauvikdas.com/papers/71/serve)。

项目用途：将「什么信息应当保留」写成明确的任务要求。定位误差大不一定意味着图片仍具有用户需要的分享价值。

---PAGE---

# 近期 DP / mDP：保护对象必须逐篇拆开

## LDP-Feat: Image Features with Local Differential Privacy

Francesco Pittaluga、Bingbing Zhuang；ICCV 2023 主会，17580–17590。每个关键点描述子先映射到公共字典，再通过 ω-subset 随机机制输出一组候选描述子。保护对象是描述子取值，目的是阻止特征反演；发布物是描述子集合。[作者全文及补充材料](https://www.francescopittaluga.com/pdf/ldp_feat_image_features_with_local_differential_privacy.pdf)。

最关键的区别：论文要保留 visual localization 作为效用。不能把它作为「DP 隐藏拍摄位置」的直接证据。每个描述子的 ε 也不是整张图片的 ε。可借鉴的是公共候选空间和可证明的随机抽样。

## Posthoc privacy guarantees for collaborative inference with modified Propose-Test-Release

Abhishek Singh 等；NeurIPS 2023 主会。针对协同推理编码，分析局部 Lipschitz 上界，通过修改后的 PTR 私有测试决定是否发布；通过时对编码加 Laplace 噪声，否则拒绝发布。定义比较输入距离在 R 内的输入对，给出 (ε,δ,R) 类型的重建隐私。[正式记录](https://papers.neurips.cc/paper_files/paper/2023/hash/5433b79562b9fa85bd5da0c95a78c907-Abstract-Conference.html)；[全文](https://proceedings.neurips.cc/paper_files/paper/2023/file/5433b79562b9fa85bd5da0c95a78c907-Paper-Conference.pdf)。

项目用途：说明「训练好的表示＋加噪」仍需敏感度和发布条件分析。这里的 R 属于输入度量，不能解释为地理半径。

## FedXDS: Leveraging Model Attribution Methods to counteract Data Heterogeneity in Federated Learning

Maximilian Andreas Hoefler 等；ICCV 2025 主会，4572–4581。warmup 分类器产生像素归因，阈值选出重要像素，掩码后加 Gaussian 噪声；共享带标签的含噪图像张量，以改善联邦分类。作者采用像素空间 L2 度量，声称 (ε,δ)-metric privacy。[正式全文](https://openaccess.thecvf.com/content/ICCV2025/papers/Hoefler_FedXDS_Leveraging_Model_Attribution_Methods_to_counteract_Data_Heterogeneity_in_ICCV_2025_paper.pdf)。

本次审读发现：式 (8) 的掩码依赖输入，但 §4.3.1 式 (12) 用同一掩码比较两个输入，证明的是固定掩码非扩张性。该推导不足以直接支持自适应选区的同一敏感度界。这是移植前须解决的条件缺口，不是对整篇论文所有结果的否定。

## LDP-Slicing: Local Differential Privacy for Images via Randomized Bit-Plane Slicing

Yuanming Cao、Chengqi Li、Wenbo He；CVPR 2026 主会，92–101。先用 Haar 小波去除 LL 低频，再把 YCbCr 像素分成 24 个 bit planes，对各位随机响应后重建图像；预算按通道和位权分配。[CVF 正式记录](https://openaccess.thecvf.com/content/CVPR2026/html/Cao_LDP-Slicing_Local_Differential_Privacy_for_Images_via_Randomized_Bit-Plane_Slicing_CVPR_2026_paper.html)；[全文 §4](https://arxiv.org/html/2603.03711v2)。

作者声明的保证粒度是 per-pixel ε-LDP；正文承认跨像素组合的整图界很松。实验保留人脸识别和分类效用，未验证位置保护。借用时还应检查小波预处理对原图邻接的传播，不能将逐像素 ε 标成位置 ε。

---PAGE---

# 重要补充：哪些不能混入近期顶会核心结论

## 旧的图像 mDP 仍有机制价值

Perceptual Indistinguishability-Net (PI-Net): Facial Image Obfuscation With Manipulable Semantics，Jia-Wei Chen 等，CVPR 2021，6478–6487。它以图像感知相似性定义 PI，并实现人脸模糊化与语义控制。超出本轮时间窗，也不是自然场景的位置保护。[CVF 正式记录](https://openaccess.thecvf.com/content/CVPR2021/html/Chen_Perceptual_Indistinguishability-Net_PI-Net_Facial_Image_Obfuscation_With_Manipulable_Semantics_CVPR_2021_paper.html)。

Practical Image Obfuscation with Provable Privacy，Liyue Fan，ICME 2019，784–789。其度量隐私基于视觉相似性；它是图像发布 mDP 的历史参考。NDSS 2020 页面是后续 poster 展示，不能改写成 NDSS 主会论文。[作者项目页](https://fan-group.github.io/imageprivacy/)；[NDSS poster 书目信息](https://dev.ndss-symposium.org/wp-content/uploads/2020/02/NDSS2020posters_paper_5.pdf)。

## 近期但属于其他发表类型

Masked Differential Privacy，David Schneider 等，ECCV 2024 相关 workshop 的 poster。固定掩码区分公共 / 私有视觉部分；其实现对训练中的私有 token 梯度裁剪并加 Gaussian 噪声，输出训练模型。不能描述成「给图内敏感区域加噪后发布照片」，也不能列为 ECCV 主会。[workshop 官方议程](https://privacy-preserving-computer-vision.github.io/eccv24.html)；[原始全文](https://arxiv.org/html/2410.17098v1)。

CODER: Protecting Privacy in Image Retrieval With Differential Privacy，IEEE TDSC 21(6)，5420–5430，2024，DOI 10.1109/TDSC.2024.3376532。已由 SoK 的引用追踪到，属于期刊补充；本轮未取得可靠一手全文，不复述未经逐式核验的距离和噪声公式。[SoK 正式全文](https://petsymposium.org/popets/2026/popets-2026-0128.pdf)。

Preserving Location Privacy for Buildings in Street View Images，IEEE Transactions on Privacy，2026。作者主页与 BPPM 代码提供了建筑保护的研究线索；本轮未完成正式全文核验，只列为后续补读，不给定量结论。[作者主页](https://qiangxu-sjtu.github.io/)；[BPPM 代码](https://github.com/whwh456/BPPM)。

Beyond Pixels: Semantic-aware Typographic Attack for Geo-Privacy Protection，Jiayi Zhu 等，2025 年预印本。在图片内容外增加欺骗性文字以干扰 VLM 定位。本轮未核实正式主会发表；不属于 DP。[作者预印本记录](https://arxiv.org/abs/2511.12575)。

## SoK 的作用与局限

你提供的 Metric Differential Privacy in Theory and Practice.pdf 已核对为 23 页本地稿；它将图像相关度量整理为感知 / 潜空间、SVD 与复合度量等类别。正式 SoK 已可在 PoPETs 2026(4) 查到。[SoK 出版记录](https://petsymposium.org/popets/2026/popets-2026-0128.php)。

综述适合作为检索入口；具体机制、发表类型和保证对象仍应回到原文确认。图像 mDP 文献与地理定位防御文献之间存在任务差异，不能凭「image＋privacy」将两者合并。

---PAGE---

# 对 GeoBayes 的判断：应当保留什么、补什么

以下是根据文献与本项目结果作出的研究建议，不是已验证的新机制。

## 1. 保留测量端，将贡献放在可检验的问题上

项目已有「语义线索→掩码→干预→定位信念→mPL / 归因」流程。现有 20 图诊断提示覆盖、联合处理和画质之间存在冲突；这些结果仅对固定攻击者和候选集成立。项目证据：experiments/coverage_pilot_v2/RESULTS.zh-CN.md（本轮重新读取核验）。

相比 GeoShield 的语义候选与 VPR-Cloak 的显著性，值得验证的问题是：在相同处理器、相同效用代价下，mPL 驱动的联合选择能否比这些候选策略更稳定地降低未参与选择的攻击者的定位能力？「每个区域都有 Shapley 值」本身还不构成这个结论。

## 2. 把三个空间写清楚

对象集合回答「处理哪里」；保护域回答「哪些可能取值需要不可区分」；位置空间回答「最终想隐藏的秘密是什么」。三个空间有联系，但不能互换。

第一版形式机制可采用固定区域、固定背景下的区域内容表示域。明确编码器、维度、归一化、距离和预算单位，再设计随机化。此时保证针对区域表示；位置效果另测。真实背景、区域形状、对象数量及选择行为仍可能承载位置信息。

## 3. 低维公共候选空间是值得先测试的路径

LDP-Feat 提示了一个工程选择：先建立与测试图独立的公共候选库，再对敏感内容的代码或原型进行可证明随机抽样，最后解码成图片。相较直接对巨大潜向量任意加噪，它便于检查输入域和输出概率；是否保持自然画质仍需实验。

解码器只能使用受保护表示及定义中允许固定的条件。如果重新使用未保护的原始区域、由它生成的文本或跳跃连接，就需要重新分析保证。固定背景的局部定义也不能自动升级为跨真实地点的整图 Geo-I。

## 4. 三个不能省略的数学边界

数据依赖选择：对每张图确定性固定一次 mask，不等于在 DP 比较的所有可能输入之间固定 mask。第一版可限定为条件机制；端到端版本需把选区、预算分配及辅助输出纳入分析。

预算不可混用：L∞ 的 8/255、描述子 ε、像素 ε、区域表示 ε 与公里尺度 ε 含义不同。跨机制先按画质 / 语义效用匹配，再比较经验定位风险，不能只按相同数字 ε 作图。

后处理与审计：公开代码库和论文的隐私声明不能替代本项目的证明。mPL、有限样本最大值、全遮后的真位置概率都不是一般 DP 最坏情况上界；它们可揭示失败，但不能证明所有攻击者都受保护。

---PAGE---

# 下一轮实验：先建立可靠的比较，再推进 mDP

## 实验 A：把现有 20 图变成开发集

先复现 GeoShield 的完整描述、区域与多尺度模块；加入 VPR-Cloak 或其可核验实现。保留现有 LaMa、模糊与等面积随机对照。20 张图只用于排查配置和选择参数，不再作为最终效果的唯一依据。

建立独立测试集，覆盖地名文字、地标建筑、自然环境、室内与多线索组合；预先冻结样本和参数。普通图片集与「原攻击已成功」子集分别报告，避免只选择容易定位的图片后把效果外推到全部图片。

## 实验 B：拆开选择器与处理器

固定处理器，比较 VLM 候选、显著性区域、mPL 单线索排序、mPL 联合选择及随机对照；再固定选择器，比较遮挡、LaMa、对抗扰动和候选 DP 机制。这样才能判断增益来自「选得更好」还是「扰动更强」。

同面积只适合比较区域编辑。全图小幅对抗扰动应匹配 PSNR / LPIPS、语义保留和用户评价等代价，不应因涉及全图就简单按 100% 面积判定更差。

## 实验 C：加入独立攻击者与发布后变换

至少包含当前 GeoRanker、一个检索 / VPR 攻击者和一个未参与选择的推理型 VLM。分别评估原始保护图、JPEG 重编码、缩放、裁剪与适度去噪后的图；记录重新提取线索后的攻击结果。

报告 1 / 25 / 200 / 750 / 2500 km 命中率、误差中位数及分位数、拒答率、mPL，以及画质和非敏感问答效用。拒答和定位错误分开；随机机制重复抽样并用图像级配对统计，不能把同图多次抽样当作独立图片。

## 实验 D：小规模、边界明确的 mDP 机制验证

先选一个受控内容族，例如固定牌面内的地点文字或固定建筑区域的公共原型表示。预先固定背景和区域，在明确的表示域中定义随机机制，检查概率界与解码信息流。不要立即将实验扩成「任意自然图像的完整位置 Geo-I」。

输出两套结果：形式上写表示域、距离、参数及前提；实验上写位置泄露与效用。若只有位置攻击效果改善，按经验防护报告；若表示级证明成立，也应保留其条件边界。

## 检索与证据限制

本轮按 image geolocation / visual place recognition / geoprivacy / local DP / metric DP / image release 等词族，结合 2023–2026 与会议名称检索；再沿 SoK 和相关论文参考文献追踪。正式状态以 CVF、AAAI、ACL Anthology、NeurIPS、ICLR 与 PoPETs 为主，方法以全文为主，作者代码补充复现信息。

部分 CVF / OpenReview 页面有访问限制，已用正式 PDF、会议索引或作者全文交叉核验。CODER 和建筑保护期刊全文仍有缺口，已单独标出。没有逐一穷尽所有会议全部论文，也没有重跑相关工作实验。继续同义词宽搜已主要返回重复或任务不符结果，因此停止宽搜；下一步重点应是核心论文复现与形式机制设计。

本报告结合中文技术写作规范整理；全部外部链接对应本次实际检索到的来源。报告中的建议与论文事实已分开陈述。
