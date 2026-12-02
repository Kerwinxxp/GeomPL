# ② 保护

**输入：** 照片和它的线索表（区块 ①）。**输出：** 每个 ε 下的发布图，以及参考图 R。

做法：每条线索独立抽一个假地点（诱饵），密度 ∝ exp(−ε·距离/2)，所以 ε 越小诱饵离真实地点越远。然后用 SD 1.5 重绘这条线索的区域，图像条件取诱饵附近公开照片的加权平均特征。ε → 0 时所有公开照片权重相同，得到参考图 R。

这个机制在代码里叫 **mechanism A**；公开照片库用的是 **loc200** 版本。

运行：`./run_mainline.sh protect`（在仓库根目录）。`RUNS/` = `D:/GeoBayes_runs/attacker_first_20261011/`。两个脚本都用 uv 的 Python 3.12。

| 脚本 | 做什么 | 输出 |
|---|---|---|
| `corpus_select.py` | 一次性：从 4368 张公开照片里选出 GeoCLIP 能定位到 200 km 内的 1482 张（loc200） | `RUNS/corpus_geoclip_error.npz` |
| `protect_a_render.py --corpus loc200 --all` | 对每张照片：抽诱饵并重绘，9 个 ε × 4 次；另出参考图 R | `RUNS/protect_a_loc200/<key>/{base,ref,rel_e<i>_r<r>}.png`，`meta.json` |

## 关键设定

| 设定 | 值 |
|---|---|
| ε 取值 | 0.05, 0.25, 0.5, 1, 2, 3.5, 5, 7.5, 10（单位 nats/1000 km） |
| 每个 ε 的抽样次数 | 4 |
| 重绘 | SD 1.5 inpainting + IP-Adapter 0.6，30 步，种子从 21 起 |
| 公共随机数 | 同一次抽样在不同 ε 下用同一个方位和同一个距离分位数，所以不同 ε 可以配对比较 |

都定义在 `protect_a_render.py` 开头。公开照片库的图像特征在 `D:/GeoBayes_runs/gps_control_pilot_20261004/emb.npz`，照片本身在 `data/yfcc4k/`。
