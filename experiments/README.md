# experiments/ 索引

仓库里只有当前主线。项目总览见 [HANDOVER.md](../HANDOVER.md)。带日期后缀的文件夹，大文件在 `D:/GeoBayes_runs/<同名>/`。

## 主线

| 文件夹 | 内容 | 入口 |
|---|---|---|
| [attacker_first_20261011](attacker_first_20261011/README.md) | 完整流程：分割 → GeoCLIP 选敏感区域 → mechanism A 保护 → mPL 和效用 | `run_mainline.sh` |
| [utility_tasks_20261019](utility_tasks_20261019/README.md) | 发布图在下游任务（场景、物体、属性）上的效用 | `run.sh` |
| [cue_composition_20261021](cue_composition_20261021/README.md) | 多条线索的泄露怎么组合 | `run_stage1.sh`，`run_stage2.sh` |

阅读顺序：先 `attacker_first_20261011`，另外两个都建立在它的输出上。

## 公共模块

主线脚本从这里导入代码。文件夹名是历史遗留，里面只剩被主线用到的文件。不要移动或改名。

| 路径 | 内容 |
|---|---|
| `cue_scale_pilot_20261005/common.py` | 公共定义：215 个候选地点、距离、环境激活。几乎每个脚本都 `import common as C` |
| `cue_scale_pilot_20261005/analyze.py` | 证据场和 mPL 的基础计算，`shapley_groups.py` 用 |
| `mpl_eps_expmech/runtime.py` | 虚拟环境激活的实现 |
| `mpl_eps_expmech/render.py`，`descriptors.json` | SD 1.5 重绘的封装和重绘区域的定义 |
| `attacker_geoclip/adapter.py`，`score.py` | GeoCLIP 的离线推理封装 |
| `image_utility/lpips_pilot/_deps/`（不在 git 里） | lpips 包的安装位置，见 HANDOVER 3.2 |

## 新实验放哪

一个实验一个文件夹：`experiments/<名字>_<日期>/` 放代码和小结果，`D:/GeoBayes_runs/<同名>/` 放大文件。从 `attacker_first_20261011/cue_table.py` 的 `load_table()` 读敏感区域，从 `RUNS/protect_a_loc200/` 读发布图。
