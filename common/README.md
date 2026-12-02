# 公共模块

所有区块共用的代码。一般不需要改。

| 文件 | 内容 |
|---|---|
| `repo_paths.py` | 把 `common/` 和各区块文件夹加进 `sys.path`，所以任何脚本都能导入任何区块的模块。每个脚本开头都 `import repo_paths` |
| `common.py` | 215 个候选地点、距离、`logsoftmax`、环境切换 `activate`。几乎每个脚本都 `import common as C` |
| `runtime.py` | `activate` 的实现：把一个虚拟环境的包挂进 Python 3.12 |
| `adapter.py` | GeoCLIP 的离线推理封装（`GeoClipScorer`） |
| `evidence.py` | 证据场和尺度剖面的基础计算，区块 ① 的 `shapley_groups.py` 用 |
| `render.py`，`descriptors.json` | SD 1.5 重绘的辅助函数（`work_size`，`protected_region`） |
| `sam3_seg.py`，`imaging.py` | SAM 3 的调用封装；图片缩放尺寸的规则 |
| `plotstyle.py` | 画图样式 |

## 写新脚本

开头照抄这几行，之后就可以 `import` 任何区块的模块（模块名在整个仓库里不重复）：

```python
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401
import common as C  # noqa: E402

C.activate("streetclip")   # GPU 脚本才需要；"georanker" 是 Stable Diffusion 的环境
import numpy as np  # noqa: E402   必须在 activate 之后
```

常用的读取接口：

| 想要 | 写法 |
|---|---|
| 照片名单、原图路径、运行数据目录 | `from segment import photos, original, RUNS` |
| 有敏感线索的照片、线索掩膜 | `from cue_table import load_table, sensitive_mask` |
| 候选地点和两两距离 | `C.candidates(lat, lon)`，`C.pairwise_km(points)` |
| GeoCLIP 打分 | `from adapter import GeoClipScorer` |

`evidence.py` 和 `render.py` 里除了上面列出的函数，其余是更早实验留下的代码，主线不用。
