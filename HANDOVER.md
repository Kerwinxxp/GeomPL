# GeoBayes 交接说明

一张照片会泄露拍摄地点。这个项目回答：照片里**哪些区域**在泄露、泄露**多少**、把它们换掉以后泄露**降多少**、照片**还剩多少用处**。

"泄露"由一个固定的攻击模型衡量：**GeoCLIP**（给一张图和一组候选地点，输出每个地点的概率）。它始终冻结，不训练、不微调、不替换。

## 1 框架和代码

代码按论文的框架分成 5 个区块，一个区块一个文件夹。每个文件夹里有 README，列出脚本、输入、输出和运行命令。

| 区块 | 做什么 | 文件夹 | 主要结果 |
|---|---|---|---|
| ① 提取敏感线索 | 固定词表 + SAM 3 把照片切成区域；用 GeoCLIP 和 Shapley 值算每类区域贡献多少位置证据；证据密度高于整图平均的区域就是敏感线索 | [1_extract_cues](1_extract_cues/README.md) | 线索表 `cue_table/` |
| ② 保护 | 每条线索独立抽一个假地点（诱饵），按诱饵附近的公开照片重绘该区域。ε 越小诱饵越远。ε → 0 的同样做法给出参考图 R | [2_protect](2_protect/README.md) | 发布图（在 D 盘） |
| ③ 计算 mPL | GeoCLIP 分别读发布图和参考图 R，两次信念的差就是泄露量 mPL | [3_mpl](3_mpl/README.md) | `ANALYSIS_protect_a_loc200.md` |
| ④ 效用评估 | 发布图和原图差多少，对别的任务还有多少用 | [4_utility](4_utility/README.md) | `ANALYSIS_*_content/coarse/...md` |
| ⑤ 多线索组合 | 一张照片有多条线索时，总泄露和单条线索的泄露是什么关系 | [5_composition](5_composition/README.md) | `ANALYSIS_fit.md`，`ANALYSIS_bayes.md` |
| 公共模块 | 候选地点、距离、环境切换、GeoCLIP 封装、画图样式 | [common](common/README.md) | |

①→②→③ 是主干，必须按顺序；④ 和 ⑤ 都读 ②③ 的输出。

当前规模：222 张照片进入流程，200 张有敏感线索（共 459 条），每张 9 个 ε × 4 次抽样。

## 2 三步上手

在现有机器上，打开 Git Bash，进入仓库根目录。

```bash
python check_setup.py        # 1. 体检：只读，不改任何东西。全是 [ OK ] 就继续
./run_mainline.sh tables     # 2. 用已存的打分重新算出所有结果表和图。只用 CPU，约 15 分钟
```

3\. 打开 `3_mpl/ANALYSIS_protect_a_loc200.md`（mPL 随 ε 的表）和 `3_mpl/fig_a_walk_1…5`（一张照片走完整个流程）。到这里你已经复现了主结果。

## 3 怎么跑

`run_mainline.sh` 是主干的统一入口，一个阶段对应一个区块。每个阶段都跳过已做完的部分，**中断后重新执行同一条命令就是续跑**。

| 命令 | 区块 | 设备 | 新照片耗时 |
|---|---|---|---|
| `./run_mainline.sh extract` | ① | GPU | 约 4 分钟/张 |
| `./run_mainline.sh protect` | ② | GPU | 约 2 分钟/张（含 ③ 的打分） |
| `./run_mainline.sh mpl` | ③ | GPU | 已含在上一行 |
| `./run_mainline.sh utility` | ④ | GPU | 约 1 分钟/张 |
| `./run_mainline.sh tables` | ①③④ 的表和图 | CPU | 共约 15 分钟 |
| `./run_mainline.sh all` | 以上依次 | | |

- 进度在 `D:/GeoBayes_runs/attacker_first_20261011/mainline.log`；出现 `ERROR` 时看旁边的 `<步骤>_mainline.log`。
- ④ 的下游任务和 ⑤ 有自己的运行脚本，见各自 README。
- 照片名单固定在 `D:/GeoBayes_runs/attacker_first_20261011/plan.json`。要加照片，先读 `1_extract_cues/photos.py` 的说明。
- 已完成的 222 张不要重新渲染，全部重跑要一天以上的 GPU 时间。

## 4 主要结果

**③ mPL 随 ε**（200 张照片；单位 nats/1000 km；对地点对取平均，对照片取中位数）：

| ε | 0.05 | 0.5 | 1 | 2 | 5 | 10 | 不保护 |
|---|---|---|---|---|---|---|---|
| mPL | 0.49 | 1.51 | 1.91 | 2.07 | 2.68 | 2.75 | 4.54 |

200 张照片全部在 ε = 10 时比 ε = 0.05 泄露更多。上升主要发生在 ε < 2。

**④ 效用。** 发布图与原图的相似度几乎不随 ε 变（PSNR 约 14 dB），因为每个 ε 都把敏感区域整块重绘。随 ε 明显上升的只有与位置有关的效用。

**⑤ 组合。** 把含全部线索的图整张交给 GeoCLIP，泄露 ≈ 最强的那条线索；逐条线索读出再按贝叶斯合并，泄露 ≈ 0.79 × 各线索之和。

**注意：mPL ≤ ε 不是验收标准。** ε 是机制的参数，mPL 是从攻击模型的输出里测出来的。线索之间相关，测出的 mPL 超过 ε 是预期之中的。

## 5 环境

三个 Python，每个脚本开头的说明里写着该用哪个：

| 写法 | 是什么 | 用来干什么 |
|---|---|---|
| `python x.py` | 系统 Python，需要 numpy、scipy、matplotlib、pillow | CPU 上的统计和画图 |
| `<py312> x.py` | uv 装的 Python 3.12：`~/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe` | 所有 GPU 脚本和一部分分析脚本 |
| `cue_extract/.venv/Scripts/python.exe x.py` | SAM 3 的虚拟环境 | 只有 `segment.py` |

`<py312>` 本身是空的。脚本里的 `C.activate(...)` 把一个虚拟环境的包挂进来：`"streetclip"` 挂 `cue_extract/.venv`（GeoCLIP、SAM 3），`"georanker"` 挂 `belief_elicit/.venv_gr`（Stable Diffusion、Qwen2-VL）。这两个名字和两个文件夹名是历史遗留。所以 **`import numpy` 必须写在 `activate` 之后，运行时不要加 `python -I`**。

换机器重装（我没有从零验证过）：

- 两个环境的包版本：`docs/handover/requirements_cue_extract_venv.txt`，`requirements_venv_gr.txt`。
- `uv python install 3.12`；路径不同就设环境变量 `GEOBAYES_PY`。
- `pip install diffusers==0.35.2 --target D:/GeoBayes_runs/mpl_eps_expmech/pydeps`
- `pip install lpips==0.1.4 --no-deps --target experiments/image_utility/lpips_pilot/_deps`
- 模型从本机 Hugging Face 缓存离线读取，清单见 `check_setup.py` 的输出。`facebook/sam3` 需要用自己的账号申请访问。
- 现有结果在 RTX 5080（16 GB）上跑出。同一时间只跑一个 GPU 脚本。
- 不通过 `.sh` 而是直接运行某个 Python 脚本时，先执行 `export PYTHONIOENCODING=utf-8`，否则打印特殊字符会报 `UnicodeEncodeError`。

## 6 数据

| 在哪 | 是什么 |
|---|---|
| `data/` | 测试照片（im2gps3k）及 GPS、画幅尺寸、150 个固定候选地点 |
| `data/yfcc4k/`（不在 git 里） | 公开照片库，4368 张，重绘时作参考 |
| 各区块文件夹 | 结果表 `ANALYSIS_*.md`、数字 `*_stats.json`、图 `fig_*` |
| `D:/GeoBayes_runs/`（不在 git 里） | 渲染图、GeoCLIP 打分、日志，约 100 GB。想换位置就设环境变量 `GEOBAYES_RUNS` |

D 盘上的文件夹沿用旧实验名：`attacker_first_20261011`（区块 ①②③ 和 ④ 的一部分）、`utility_tasks_20261019`（④ 的下游任务）、`cue_composition_20261021`（⑤）。

换机器要另外拷走：上面三个 D 盘文件夹，以及 `cue_scale_pilot_20261005/plan.json` 和 `render/*/original.png`、`gps_control_pilot_20261004/emb.npz`、`mpl_eps_expmech/pydeps`；`data/yfcc4k/`；`data/sample_images/` 里未入 git 的 26 张照片；模型缓存；两个虚拟环境。`plan.json` 里的 `path` 是绝对路径，已有结果的分析不受影响，加新照片前要改。

**数据规定：** 报告和图里不出现地址、经纬度、Flickr 作者名，不放照片缩略图。不要把照片和 GPS 传给外部服务（例如在线 API）。`data/yfcc4k/` 不提交到 git。

## 7 名词

| 词 | 含义 |
|---|---|
| 候选集 | 每张照片 215 个地点：真实地点 + 周围 8 个半径（1–3000 km）各 8 个点 + 150 个全球固定点 |
| 信念 q | 候选集上的概率，`softmax(GeoCLIP 分数 / 1.33)` |
| 参考图 R | 敏感区域按"全球平均内容"重绘的图，相当于 ε → 0。信念的基准 |
| mPL | 先算每个地点的证据 `F(c) = log q_发布图(c) − log q_R(c)`，再对地点对取 `|F(a) − F(b)| / 距离` |
| ε | 机制的隐私参数，越小保护越强。诱饵的密度 ∝ exp(−ε·距离/2) |
| mechanism A，loc200 | 当前保护机制在代码里的名字；loc200 是公开照片库的筛选版本（GeoCLIP 能定位到 200 km 内的 1482 张） |
| 玩家，联盟 | Shapley 的术语：玩家 = 一类区域；联盟 = 保留哪些玩家、抹掉哪些 |
| key | 照片的短编号，所有按照片存的文件都以它命名 |

## 8 写代码的约定

- 攻击模型只有一个且冻结。mPL 从它的输出读，不把机制的公式代进去算。
- 定义先于数字：分析脚本先在开头写清要算什么、怎么汇总，再运行。
- 新实验放一个新文件夹，大文件放 `D:/GeoBayes_runs/<同名>/`。脚本开头照抄现有脚本的三行（`HERE`、`sys.path.insert`、`import repo_paths`），就能导入任何区块的模块。
- 渲染和打分脚本可续跑；扩充照片前先备份结果表和 `cue_table/`。

## 9 尚未完成

1. 论文正文的数字还是 92 张照片的版本，当前结果是 200 张。
2. ⑤ 的贝叶斯合并读法是否写进论文主线，尚未决定。
3. 效用几乎不随 ε 变（见第 4 节），这个问题没有解决。
4. 敏感线索目前是类别级（如"所有建筑"），没有再细分。

论文和幻灯片不在这个仓库里，向项目负责人要。
