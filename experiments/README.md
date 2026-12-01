# experiments/ 索引

25 个文件夹。**先看状态一列**：只有标"主线"的 3 个是当前工作，"依赖"的 4 个不要删也不用读懂，其余是已经结束的探索，读它们只是为了了解某个想法为什么被放弃。

项目总览见 [HANDOVER.md](../HANDOVER.md)。带日期后缀的文件夹，大文件在 `D:/GeoBayes_runs/<同名>/`。

## 主线

| 文件夹 | 内容 | 入口 |
|---|---|---|
| [attacker_first_20261011](attacker_first_20261011/README.md) | 完整流程：分割 → GeoCLIP 选敏感区域 → mechanism A 保护 → mPL 和效用 | `run_mainline.sh` |
| [utility_tasks_20261019](utility_tasks_20261019/README.md) | 发布图在下游任务（场景、物体、属性）上的效用 | `run.sh` |
| [cue_composition_20261021](cue_composition_20261021/README.md) | 多条线索的泄露怎么组合 | `run_stage1.sh`，`run_stage2.sh` |

## 主线依赖的旧文件夹

主线脚本从这里导入代码或读数据。不要移动、改名或删除。

| 文件夹 | 主线用到的部分 |
|---|---|
| `cue_scale_pilot_20261005` | `common.py`：候选地点、距离、环境激活。前 48 张照片的名单和原图也来自这个实验 |
| `mpl_eps_expmech` | `runtime.py`：虚拟环境激活；`render.py`：重绘区域的定义。`D:/GeoBayes_runs/mpl_eps_expmech/pydeps` 里有 diffusers |
| `attacker_geoclip` | `adapter.py`：GeoCLIP 离线推理封装 |
| `gps_control_pilot_20261004` | `D:/GeoBayes_runs/gps_control_pilot_20261004/emb.npz`：公开照片库的图像特征。IP-Adapter 重绘的做法也源自这里 |
| `image_utility` | `lpips_pilot/_deps/`：lpips 包 |

## 已结束的探索

按时间倒序。"结论"一列是当时得到的结果。

| 文件夹 | 问题 | 结论 |
|---|---|---|
| `released_match_check_20261018` | 按发布部分去匹配公开照片，重绘能更像真实地点吗 | 不明显，方向关闭 |
| `content_match_check_20261018` | 用内容最像的公开照片做条件，能提高上限吗 | 整图匹配有效，但实际可用的匹配方式不行 |
| `single_photo_ceiling_20261016` | 只用一张公开照片做条件的上限 | 失败 |
| `category_ceiling_20261016` | 按类别建公开照片库值不值得 | 不值得 |
| `seg_probe_20261011` | 不用 LLM 怎么分割整张照片 | 选定"固定词表 + SAM 3"，成为主线第 1 步 |
| `cue_scale_pilot_20261005` | 每条线索在哪个空间尺度上泄露 | GeoCLIP 能分辨细尺度；产出第一版线索表（GPT-4o 提线索），已被主线取代 |
| `gps_control_pilot_20261004` | 能否直接用假 GPS 做重绘条件 | 局部重绘能去掉真实证据，但几乎种不进假地点的证据 |
| `mpl_cue_reliability` | 线索级 mPL 的测量是否可靠 | 执行记录，方案见 `docs/research/MPL_CUE_RELIABILITY_PLAN_20260930.md` |
| `mpl_eps_expmech` | 城市集合上的指数机制 + SD 1.5 重绘，mPL 随 ε | 早期版本的保护机制，已被 mechanism A 取代 |
| `distance_bridge` | 像素距离和地理距离能否换算 | 探索性 |
| `geo_semantic_release`，`city_geo_replacement` | 在候选城市之间替换内容的发布机制 | 探索性，已被取代 |
| `synthetic_bayes` | 合成世界里，精确贝叶斯的 mPL 与模型测出的 mPL 是否一致 | 补充材料；项目原则是先在真实照片上做 |
| `image_utility` | 像素加噪方案的图像保真度 | 属于旧方案 |
| `pixel_laplace_pilot`，`pixel_exponential_pilot`，`latent_laplace_demo` | 像素级 Laplace / 指数噪声保护 | 2026 年 9 月的旧主线，已被取代 |
| `attacker_streetclip` | 把攻击模型换成 StreetCLIP 重复旧实验 | 属于旧方案；当前只用 GeoCLIP |
| `doxbench_smoke_v1`，`doxbench_pilot20_v1` | DoxBench 街道级数据上的测量 | 暂停。数据有使用限制，不得外传 |
| `yfcc4k_v1` | YFCC4k 上的旧测量流程 | 属于旧方案；主线只把 YFCC 照片当公开照片库 |
