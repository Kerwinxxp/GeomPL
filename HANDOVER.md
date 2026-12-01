# GeoBayes 交接说明

写给接手这个项目的人。读完这一页，你应该能：知道项目在做什么、检查环境、重新算出所有结果表和图、在新照片上跑完整流程。

目录：[1 项目在做什么](#1-项目在做什么) · [2 三十分钟上手](#2-三十分钟上手) · [3 环境](#3-环境) · [4 数据放在哪](#4-数据放在哪) · [5 主线怎么跑](#5-主线怎么跑) · [6 结果在哪看](#6-结果在哪看) · [7 两个后续实验](#7-两个后续实验) · [8 名词表](#8-名词表) · [9 代码约定](#9-代码约定) · [10 常见问题](#10-常见问题) · [11 哪些是旧内容](#11-哪些是旧内容) · [12 尚未完成的事](#12-尚未完成的事)

---

## 1 项目在做什么

一张照片会泄露拍摄地点。我们想回答三个问题：

1. 照片里**哪些区域**在泄露位置？
2. 泄露了**多少**？
3. 把这些区域换掉以后，泄露**降了多少**，照片**还剩多少用处**？

"泄露"由一个固定的攻击模型来衡量。攻击模型是 **GeoCLIP**（给一张图和一组候选地点，输出每个地点的概率）。它训练好以后就冻结，整个项目从不重新训练或微调它。

主线分三步：

| 步骤 | 做什么 | 用什么 |
|---|---|---|
| 1 分割 | 用一份固定的 100 词词表让 SAM 3 把整张照片切成若干区域（建筑、植被、天空……） | SAM 3 |
| 2 选敏感区域 | 把区域按 9 个类别合并成"玩家"，逐个组合抹掉再让 GeoCLIP 看，用 Shapley 值算每个玩家贡献了多少位置证据；证据密度高于整图平均的就是**敏感区域** | SD 1.5 重绘 + GeoCLIP |
| 3 保护并测量 | 每个敏感区域独立抽一个假地点（诱饵），按假地点附近的公开照片重绘该区域；隐私参数 ε 越小，假地点越远、画的内容越泛。然后让 GeoCLIP 看发布图，算 **mPL**（泄露量），并测各种效用 | SD 1.5 + IP-Adapter + GeoCLIP |

第 3 步的保护机制在代码里叫 **mechanism A**，公开照片库的版本叫 **loc200**。当前所有结果都是这个组合。

规模：222 张照片进入流程，其中 200 张有敏感区域（共 459 个区域），每张 9 个 ε × 4 次抽样。

---

## 2 三十分钟上手

在这台机器上（环境和数据都在），打开 Git Bash，进入仓库根目录：

**第一步：体检。** 只读，不改任何东西。

```bash
python scripts/check_setup.py
```

全部是 `[ OK ]` 就可以继续。出现 `[MISS]` 时，行尾会写缺什么、看本文哪一节。

**第二步：从已有的打分重新算出主线的结果表和图。** 只用 CPU，约十几分钟，不需要 GPU。

```bash
cd experiments/attacker_first_20261011
./run_mainline.sh analyze
./run_mainline.sh figures
```

**第三步：看结果。** 打开 `experiments/attacker_first_20261011/ANALYSIS_protect_a_loc200.md`（mPL 随 ε 的表）和同目录的 `fig_a_walk_1..5` 五张图（一张照片走完整个流程）。

做到这里，你已经复现了论文主结果的数字。想从头跑新照片，看第 5 节。

---

## 3 环境

### 3.1 三个 Python，这是最容易搞混的地方

项目里同时用三个解释器。**每个脚本 docstring 的最后几行都写着该用哪个**，照抄即可。

| 写法 | 实际是什么 | 用来干什么 |
|---|---|---|
| `python xxx.py` | 系统 Python（现在是 3.14），需要 numpy、scipy、matplotlib、pillow | 纯 CPU 的统计和画图 |
| `<uv python 3.12> xxx.py` | `~/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe` | 所有 GPU 脚本，以及一部分分析脚本 |
| `cue_extract/.venv/Scripts/python.exe xxx.py` | SAM 3 的虚拟环境 | 只有 `segment.py`（分割）用 |

第二个解释器本身是空的（没有 numpy、torch）。脚本开头的 `C.activate("georanker")` 或 `C.activate("streetclip")` 会把下面两个虚拟环境之一的包目录挂进来：

| activate 的名字 | 挂载的环境 | 里面有什么 |
|---|---|---|
| `streetclip` | `cue_extract/.venv` | torch、transformers 5、geoclip 1.2.0（GeoCLIP 打分、SAM 3） |
| `georanker` | `belief_elicit/.venv_gr`，外加 `D:/GeoBayes_runs/mpl_eps_expmech/pydeps` 里的 diffusers 0.35.2 | torch、transformers 4、peft（SD 1.5 重绘、Qwen2-VL） |

名字 "georanker" 是历史遗留（早期攻击模型叫 GeoRanker），现在这个环境只用来跑 Stable Diffusion。激活函数在 `experiments/mpl_eps_expmech/runtime.py`。

**后果：** 用到 `activate` 的脚本里，`import numpy` 必须写在 `activate` 之后；运行时不要加 `python -I`。否则会报 `ModuleNotFoundError: No module named 'numpy'`。

### 3.2 换机器时怎么装

我只在现有机器上验证过环境，没有从零重装过。重装时按下面的来：

- 两个虚拟环境的精确包版本已导出到 `docs/handover/requirements_cue_extract_venv.txt` 和 `docs/handover/requirements_venv_gr.txt`。
- Python 3.12 用 `uv python install 3.12` 安装；如果路径和上表不同，设置环境变量 `GEOBAYES_PY` 指向它。
- diffusers 单独装到一个目录：`pip install diffusers==0.35.2 --target <RUNS>/mpl_eps_expmech/pydeps`。
- lpips 也单独装到一个目录（不在 git 里）：`pip install lpips==0.1.4 --no-deps --target experiments/image_utility/lpips_pilot/_deps`。只有内容代价阶段用到。
- 显卡：现有结果在 RTX 5080（16 GB 显存）上跑出，torch 是 2.11.0+cu128。

### 3.3 模型权重

全部从本机 Hugging Face 缓存（`~/.cache/huggingface/hub`）离线读取，脚本默认设置了 `HF_HUB_OFFLINE=1`。

| 模型 | 用途 |
|---|---|
| `facebook/sam3` | 分割。Hugging Face 上是受限模型，需要用自己的账号申请访问 |
| `openai/clip-vit-large-patch14` | GeoCLIP 的图像骨干；场景识别任务 |
| GeoCLIP 1.2.0 自带权重 | 在 `cue_extract/.venv` 的 geoclip 包里，随 `pip install geoclip==1.2.0` 安装 |
| `stable-diffusion-v1-5/stable-diffusion-inpainting` | 重绘 |
| `h94/IP-Adapter` | 重绘时的图像条件 |
| `Qwen/Qwen2-VL-7B-Instruct` | 只有效用评估用（图像描述、属性问答） |
| `IDEA-Research/grounding-dino-base` | 只有效用评估用（物体检测任务） |
| `roberta-large` | 只有效用评估用（BERTScore） |

`check_setup.py` 会逐个检查这些是否存在。

---

## 4 数据放在哪

数据分两处。**代码和小结果在仓库里，大文件在 D 盘。**

### 4.1 仓库里

| 路径 | 内容 |
|---|---|
| `data/sample_images/` + `data/subset200_hires.jsonl` | 测试照片（im2gps3k 的 200 张）及其 GPS |
| `data/yfcc4k/`（不入 git） | 公开照片库，4368 张 YFCC 照片 + GPS，重绘时作参考 |
| `output/location150_min1km_20261003/gallery.json` | 候选地点里固定的 150 个锚点 |
| `experiments/<实验名>/` | 每个实验的代码、`ANALYSIS_*.md` 结果表、`*_stats.json`、图 |

### 4.2 D 盘：`D:/GeoBayes_runs/<实验名>/`

渲染出的图片、GeoCLIP 打分（`.npz`）、日志都在这里，与仓库里的实验文件夹同名。当前三个实验合计约 100 GB（主线 87 GB，线索组合 15 GB，下游任务 0.2 GB），绝大部分是渲染出的 PNG。

想放到别处，设置环境变量即可，所有主线脚本都认：

```bash
export GEOBAYES_RUNS=/e/GeoBayes_runs
```

### 4.3 换机器需要拷走的东西

仓库本身不够，还要这些（都不在 git 里）：

1. `D:/GeoBayes_runs/` 下的 `attacker_first_20261011`、`cue_composition_20261021`、`utility_tasks_20261019`，以及它们依赖的 `cue_scale_pilot_20261005/plan.json` 和 `render/*/original.png`、`gps_control_pilot_20261004/emb.npz`、`mpl_eps_expmech/pydeps`。
2. `data/yfcc4k/`。
3. Hugging Face 缓存里上表的模型。
4. 两个虚拟环境（或按 3.2 重装）。

5. `data/sample_images/` 里第 4 批补充的 26 张照片（未入 git；原图的 PNG 副本已在运行数据的 `originals/` 里）。

注意：`attacker_first_20261011/plan.json` 里的 `path` 字段是绝对路径。下游脚本只读 `originals/<key>.png`，所以拷到新机器后已有结果仍可分析；但要加新照片时需要先让 `path` 指向新位置。

### 4.4 数据使用规定（必须遵守）

- DoxBench 和 im2gps 数据有使用限制：**图片、GPS、地址都不能传到本机以外的任何服务**。
- 报告和图里不出现地址、经纬度、Flickr 作者名，不放照片缩略图。
- `data/doxbench/`、`data/yfcc4k/` 永远不提交到 git（`.gitignore` 已设置）。

---

## 5 主线怎么跑

统一入口：`experiments/attacker_first_20261011/run_mainline.sh`。每个阶段都会跳过已经做完的部分，所以**中断后重新执行同一条命令就是续跑**。

| 命令 | 设备 | 做什么 | 新照片耗时 |
|---|---|---|---|
| `./run_mainline.sh select` | GPU | 分割 → 划分 → 玩家 → 各组合重绘并打分 → Shapley → 敏感区域表 | 约 4 分钟/张 |
| `./run_mainline.sh protect` | GPU | mechanism A 生成发布图（9 个 ε × 4 次）并打分 | 约 2 分钟/张 |
| `./run_mainline.sh utility` | GPU | 内容代价、粗粒度位置效用、CLIP 相似度、图像描述 | 约 1 分钟/张 |
| `./run_mainline.sh analyze` | CPU | 由打分算出 `ANALYSIS_*.md` 和 `*_stats.json` | 共十几分钟 |
| `./run_mainline.sh figures` | CPU | 画报告用的图 | 几分钟 |
| `./run_mainline.sh all` | | 以上依次执行 | |

进度写在 `D:/GeoBayes_runs/attacker_first_20261011/mainline.log`。出现 `ERROR` 的行表示某阶段失败，旁边的 `<阶段>_mainline.log` 有完整报错。

每个阶段对应的脚本、输入和输出见 [experiments/attacker_first_20261011/README.md](experiments/attacker_first_20261011/README.md)。

**照片名单**固定在 `D:/GeoBayes_runs/attacker_first_20261011/plan.json`，`run_mainline.sh` 不会改它。要加照片，先读 `photos.py` 的 docstring（名单的每次扩充都有预先写好的规则），再改它并运行 `python photos.py`。

**不要重跑的东西：** 已完成的 222 张照片不需要、也不应该重新渲染。全部重跑要一天以上的 GPU 时间（上一次 100 张照片从分割到出图共 11 小时）。

---

## 6 结果在哪看

所有结果都是 `ANALYSIS_*.md`（表）+ 同名 `*_stats.json`（数字）+ `fig_*.png/.pdf`（图）。

### 主线（`experiments/attacker_first_20261011/`）

| 想知道什么 | 看哪个文件 |
|---|---|
| 哪些类别的区域敏感、Shapley 测量是否可靠 | `ANALYSIS_groups.md`，`fig_groups.png` |
| **mPL 随 ε 怎么变（主结果）** | `ANALYSIS_protect_a_loc200.md`，`fig_a_walk_5_mpl` |
| 一张照片走完整个流程的示意 | `fig_a_walk_1_cues` … `fig_a_walk_4_examples` |
| 发布图和原图差多少（PSNR、LPIPS、描述一致性） | `ANALYSIS_protect_a_loc200_content.md` |
| 发布图还能认出国家/大洲吗 | `ANALYSIS_protect_a_loc200_coarse.md` |
| 假地点离真地点多远 | `ANALYSIS_protect_a_loc200_geo_utility.md` |

主结果的几个数（200 张照片，mPL 单位 nats/1000 km，对地点对取平均、对照片取中位数）：

| ε | 0.05 | 0.5 | 1 | 2 | 5 | 10 | 不保护 |
|---|---|---|---|---|---|---|---|
| mPL | 0.49 | 1.51 | 1.91 | 2.07 | 2.68 | 2.75 | 4.54 |

200 张照片中 200 张在 ε = 10 时的 mPL 高于 ε = 0.05。上升主要发生在 ε < 2，之后趋平。

### 论文和汇报材料

- 论文：`paper/overleaf_20261013_revised/`。只改这个文件夹；Overleaf 上的图一律用 PDF，不上传 PNG。**论文里的数字还是 92 张照片的版本，尚未更新到 200 张。**
- 开题幻灯片及其生成脚本：`docs/research/proposal_deck_20261029/`。

---

## 7 两个后续实验

它们都读主线的发布图，所以要在主线跑完以后跑。各自文件夹里有 README。

| 实验 | 问题 | 入口 | 主要结论 |
|---|---|---|---|
| [utility_tasks_20261019](experiments/utility_tasks_20261019/README.md) | 发布图对下游任务（场景、物体、属性）还有多少用 | `run.sh`，`run_references.sh` | 多数任务的一致率几乎不随 ε 变化；随 ε 上升的是位置任务（国家、大洲）和两个属性问题（人物、主体） |
| [cue_composition_20261021](experiments/cue_composition_20261021/README.md) | 一张照片有多条线索时，总泄露和单条线索泄露是什么关系 | `run_stage1.sh`，`run_stage2.sh`，然后各分析脚本 | 整图读出 ≈ 最强单线索；逐线索贝叶斯合并 ≈ 0.79 × 各线索之和 |

---

## 8 名词表

| 词 | 含义 |
|---|---|
| 攻击模型 / attacker | 冻结的 GeoCLIP。输入图片和候选地点，输出各地点的分数 |
| 候选集 | 每张照片 215 个地点：真实地点 1 个 + 以它为圆心 8 个半径（1–3000 km）各 8 个点 + 150 个全球固定锚点 |
| 信念 q | 候选集上的概率分布，`softmax(GeoCLIP 分数 / 1.33)` |
| 参考图 R / prior | 把敏感区域全部用"全球平均内容"重绘的图，相当于 ε → 0 的发布图。信念的基准 |
| mPL | 泄露量。先算每个地点的证据 `F(c) = log q_发布图(c) − log q_R(c)`，再对所有地点对取 `|F(a) − F(b)| / 距离`，单位 nats/1000 km。报告"对地点对取平均"和"取最大"两种 |
| ε (eps) | 机制的隐私参数，单位 nats/1000 km。越小保护越强 |
| 诱饵 / decoy | 给某个区域抽的假地点，密度 ∝ exp(−ε·距离/2) |
| mechanism A | 当前的保护机制：每个敏感区域独立抽诱饵，按诱饵附近公开照片的平均特征重绘 |
| loc200 | 公开照片库的筛选版本：只留 GeoCLIP 能定位到 200 km 以内的 1482 张（共 4368 张） |
| 线索 / cue / 敏感区域 | cue table 里被选中的区域，见 `cue_table/cue_table.json` |
| 玩家 / player，联盟 / coalition | Shapley 计算中的术语：玩家 = 一个类别的区域；联盟 = 保留哪些玩家、抹掉哪些 |
| key | 照片的短编号（Flickr id 的数字部分），所有按照片存的文件都以它命名 |

**一个容易误解的点：mPL ≤ ε 不是验收标准。** ε 是机制参数，mPL 是从攻击模型输出里测出来的量。线索之间相关，测出的 mPL 超过 ε 是预期之中的；我们做的是测量并与 ε 对比，不是证明一个上界。

---

## 9 代码约定

接着写代码时请保持这些习惯，它们是结果可信的原因。

- **一个实验一个文件夹**，代码和小结果在 `experiments/<名字>_<日期>/`，大文件在 `D:/GeoBayes_runs/<同名>/`。删掉这两个文件夹就能完整移除一个实验。
- **定义先于数字。** 每个分析脚本的 docstring 里先写清楚要算什么量、怎么汇总、预期是什么，然后才运行。事后补做的检查要标明 "post hoc"。
- **攻击模型只有一个且冻结。** 不要对每个 ε 重新拟合攻击者，也不要换攻击模型做主线结论。
- **mPL 从攻击模型的输出读**，不要把机制的公式代进去算。
- **可续跑。** 渲染和打分脚本遇到已有输出就跳过。
- **公共随机数。** 同一次抽样在不同 ε 下用同一个方位和同一个距离分位数，所以诱饵沿一条大圆随 ε 移动，不同 ε 之间可配对比较。
- **扩充前先备份。** `results_48/`、`results_100/`、`results_200/` 是每次扩充照片前的结果快照，不要删。
- 脚本里凡是带 `_v1` 后缀的文件都是被替换掉的旧版本，留作记录。

---

## 10 常见问题

| 现象 | 原因和处理 |
|---|---|
| `ModuleNotFoundError: No module named 'numpy'` | 用错了解释器，或者 `import numpy` 写在了 `C.activate(...)` 之前，或者加了 `python -I`。见 3.1 |
| `RuntimeError: Run GPU scripts with ...python.exe` | 这个脚本必须用 uv 的 Python 3.12 |
| 联网下载模型失败 / `OfflineModeIsEnabled` | 模型不在本机缓存。见 3.3；脚本默认离线，不会自动下载 |
| 显存不足 | 同一时间只跑一个 GPU 脚本。不要同时开两个 `run_mainline.sh` |
| 找不到 `D:/GeoBayes_runs/...` | 运行数据不在默认位置，设置 `GEOBAYES_RUNS` |
| 中文或特殊字符打印报错 | 运行前 `export PYTHONIOENCODING=utf-8`（各 `.sh` 已设置） |
| `.sh` 脚本怎么运行 | 用 Git Bash，不是 PowerShell 或 cmd |
| 重跑分析后数字有极小变化 | 不应该出现：分析脚本的 bootstrap 都固定了种子。出现了就先查是否改了输入 |

---

## 11 哪些是旧内容

`experiments/` 下有 25 个文件夹，**只有 3 个是当前主线**，另有 4 个是主线依赖的旧文件夹，其余都是已结束的探索。完整清单和状态见 [experiments/README.md](experiments/README.md)。

仓库里还有一些讲旧方案的文档和代码，读到时不要当成现状：

- `belief_elicit/`、`cue_extract/`、`experiments/pixel_laplace_pilot/`：2026 年 9 月以前的方案（GPT-4o 提线索、GeoRanker 攻击、像素加噪声）。主线只用到其中的两个虚拟环境、`cue_extract/imaging.py` 和 `cue_extract/results_sam3/` 里记录的画幅尺寸。
- `docs/research/PROJECT_MAINLINE_AND_NEXT_STEPS.md` 等 9 月的文档：同上。
- 主线文件夹里的 `protect_render.py`、`learned_attacker.py`、`fixed_attacker.py`：mechanism A 之前的保护机制和攻击者变体，结论是不采用，保留作记录。

---

## 12 尚未完成的事

交接时的真实状态，按重要性排序：

1. **代码在分支 `handover-20261201` 上，还没有合并到 `main`，也没有推送到 GitHub。** 推送前请确认：提交里含 `cue_table.json` 中的照片 GPS 和带照片内容的结果图，是否允许上传由项目负责人决定。其余探索性实验文件夹、第 4 批的 26 张原始照片仍未入 git。
2. **论文数字未更新。** 论文正文仍是 92 张照片的数字，当前结果是 200 张。
3. **贝叶斯合并读法是否进论文主线**尚未决定（见 cue_composition 的 README）。
4. **效用问题未解决。** mechanism A 把敏感区域整块重绘，所以发布图与原图的相似度几乎不随 ε 变化（PSNR 约 14 dB）。目前只有与位置有关的效用随 ε 上升。
5. **第二轮细分没做。** 敏感区域目前是类别级（如"所有建筑"），没有再拆成更小的区域。
