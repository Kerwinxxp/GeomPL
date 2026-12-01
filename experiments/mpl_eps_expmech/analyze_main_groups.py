"""Main quantity by cue group (keyed by image_id): knee, plateau, plateau/original for both attackers,
plus GeoRanker's face-value p(true city) on the original and on the true-city render, because mPL is
unsigned: a plateau can be high while the posterior peaks at a wrong city.
Group = display group (viz_v2.GROUPS) with the largest protected area; "small" when region < 3%.
Output: results/main_by_group.md / .json
Run: python experiments/mpl_eps_expmech/analyze_main_groups.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runtime import ROOT  # noqa: E402

sys.path.insert(0, str(ROOT))
import data  # noqa: E402
import scores  # noqa: E402
from viz_v2 import group_of  # noqa: E402

RESULTS = HERE / "results"
ORDER = ["all", "nature", "buildings, landmarks", "road, vehicles", "people, commerce", "text, signs", "other", "sky",
         "small (<3%)"]
ZH = {"all": "全部", "nature": "自然（植被/地形/水体）", "buildings, landmarks": "建筑/地标", "road, vehicles": "道路/车辆",
      "people, commerce": "人物/商业", "text, signs": "文字/招牌", "other": "其他", "sky": "天空",
      "small (<3%)": "小物体（<3% 画面）"}


def groups_by_image():
    from extract_v2_greedy import cue_list
    jobs, table = scores.load("c1", "selected")
    recs = {r["image_id"]: r for r in data.load_images()}
    out = {}
    for item in jobs["images"]:
        t = table.get(item["image_id"])
        if not t or not scores.complete(item, t):
            continue
        cues = cue_list(recs[item["image_id"]])
        area = {}
        for i in item["cues"]:
            g = group_of(cues[i]["category"])[0]
            area[g] = area.get(g, 0) + int(cues[i]["raw"].sum())
        L = item["gt_cluster"]
        out[item["image_id"]] = dict(
            group="small (<3%)" if item.get("mask_frac", 0) < 0.03 else max(area, key=area.get),
            p_true_orig=float(np.exp(t["original"][0][L])),
            p_true_render=float(np.exp(scores.seed_mean(t[L])[L])))
    return out


def main():
    info = groups_by_image()
    main_ = {att: {r["image_id"]: r for r in json.load(open(RESULTS / f"main_{att}.json", encoding="utf-8"))["images"]}
             for att in ("georanker", "streetclip")}
    lines = [("| group | n | region | GeoRanker knee eps* | GeoRanker plateau | plateau / original | p(true): original -> "
              "true-city render | StreetCLIP knee | StreetCLIP plateau |"), "|---|---|---|---|---|---|---|---|---|"]
    zh = [("| 线索类型 | 张数 | 保护区域占比 | GeoRanker 转折点 ε* | GeoRanker 平台 | 平台/原图 | 真实城市概率：原图 → 按真实城市重画 | "
           "StreetCLIP 转折点 | StreetCLIP 平台 |"), "|---|---|---|---|---|---|---|---|---|"]
    js = {}
    for k in ORDER:
        ids = [i for i, v in info.items() if k == "all" or v["group"] == k]
        if not ids:
            continue
        g = [main_["georanker"][i] for i in ids]
        s = [main_["streetclip"][i] for i in ids]
        row = dict(n=len(ids), region=float(np.median([x["region"] for x in g])),
                   knee_g=float(np.median([x["knee"] for x in g])), plateau_g=float(np.median([x["plateau"] for x in g])),
                   ratio_g=float(np.median([x["plateau_over_original"] for x in g if x["plateau_over_original"]])),
                   p_orig=float(np.median([info[i]["p_true_orig"] for i in ids])),
                   p_render=float(np.median([info[i]["p_true_render"] for i in ids])),
                   knee_s=float(np.median([x["knee"] for x in s])), plateau_s=float(np.median([x["plateau"] for x in s])))
        js[k] = row
        cells = (f"{row['n']} | {row['region']:.2f} | {row['knee_g']:.2f} | {row['plateau_g']:.2f} | {row['ratio_g']:.0%} | "
                 f"{row['p_orig']:.2f} -> {row['p_render']:.2f} | {row['knee_s']:.2f} | {row['plateau_s']:.2f} |")
        lines.append(f"| {k} | {cells}")
        zh.append(f"| {ZH[k]} | {cells.replace('->', '→')}")
    (RESULTS / "main_by_group.md").write_text("\n".join(lines) + "\n\n" + "\n".join(zh) + "\n", encoding="utf-8")
    (RESULTS / "main_by_group.json").write_text(json.dumps(js, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
