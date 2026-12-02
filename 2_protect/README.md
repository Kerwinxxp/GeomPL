# Block 2: Protect

**Input:** a photo and its cue table (block 1). **Output:** the releases at every ε, and the reference release R.

Every cue gets its own fake place (a decoy), drawn with density ∝ exp(−ε·distance/2), so a smaller ε puts the decoy farther from the true place. The region of the cue is then redrawn with SD 1.5, conditioned on the weighted average feature of the public photos near the decoy. With ε → 0 all public photos have the same weight, which gives the reference release R.

In the code this mechanism is called **mechanism A**, and the public photo corpus it uses is the **loc200** version.

Run: `./run_mainline.sh protect` (at the repository root). `RUNS/` = `D:/GeoBayes_runs/attacker_first_20261011/`. Both scripts use the uv Python 3.12.

| Script | What it does | Output |
|---|---|---|
| `corpus_select.py` | One-off: selects the 1482 of the 4368 public photos that GeoCLIP locates within 200 km (loc200) | `RUNS/corpus_geoclip_error.npz` |
| `protect_a_render.py --corpus loc200 --all` | For every photo: draws the decoys and redraws the cues, 9 values of ε × 4 draws; also produces the reference release R | `RUNS/protect_a_loc200/<key>/{base,ref,rel_e<i>_r<r>}.png`, `meta.json` |

## Key settings

| Setting | Value |
|---|---|
| Values of ε | 0.05, 0.25, 0.5, 1, 2, 3.5, 5, 7.5, 10 (nats per 1000 km) |
| Draws per ε | 4 |
| Redraw | SD 1.5 inpainting + IP-Adapter 0.6, 30 steps, seeds from 21 |
| Common random numbers | One draw uses the same bearing and the same distance quantile at every ε, so different values of ε can be compared in pairs |

All of them are defined at the top of `protect_a_render.py`. The image features of the public corpus are in `D:/GeoBayes_runs/gps_control_pilot_20261004/emb.npz`; the photos themselves are in `data/yfcc4k/`.
