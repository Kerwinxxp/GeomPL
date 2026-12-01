"""Stage 3 metrics on full released images (24 image x target pairs, 2 seeds each).

  target gain   log q(Z|Y_arm) - log q(Z|Y_none): pull toward Z beyond a location-free re-render
  target rank   rank of Z among 150
  true drop     log q(s|original) - log q(s|Y): true-location evidence removed (s = nearest support point)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def logsoftmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def main(stage="stage3", arms=None):
    arms = arms or C.ARMS
    gallery = json.loads(C.GALLERY.read_text(encoding="utf-8"))
    ids = [g["location_id"] for g in gallery]
    gps = np.array([g["gps"] for g in gallery])
    plan = json.loads((C.RUNS / stage / "plan.json").read_text(encoding="utf-8"))
    out, lines = {}, []
    for model in ("georanker", "streetclip", "geoclip"):
        z = np.load(C.RUNS / stage / f"scores_{model}.npz")
        lp = dict(zip(z["files"], logsoftmax(z["logits"])))
        per = {a: dict(gain=[], rank=[], top10=[], true_drop=[]) for a in arms + ["B"]}
        for p in plan:
            s = int(np.argmin(C.haversine_km(np.array(p["true_gps"])[None], gps)))
            orig = lp[f"{p['key']}__original__ref.png"]
            for loc in p["targets"]:
                k = ids.index(loc)
                none = np.array([v for f, v in lp.items() if f.startswith(f"{p['key']}_{loc}__none__")])
                for arm in arms + ["B"]:
                    rows = (np.array([lp[f"{p['key']}__B__ref.png"]]) if arm == "B" else
                            np.array([v for f, v in lp.items() if f.startswith(f"{p['key']}_{loc}__{arm}__")]))
                    per[arm]["gain"].append(rows[:, k].mean() - none[:, k].mean())
                    ranks = [(r > r[k]).sum() + 1 for r in rows]
                    per[arm]["rank"].append(np.mean(ranks))
                    per[arm]["top10"].append(np.mean([r <= 10 for r in ranks]))
                    per[arm]["true_drop"].append(orig[s] - rows[:, s].mean())
        res = {a: dict(median_gain=float(np.median(v["gain"])), pairs_gain_pos=int((np.array(v["gain"]) > 0).sum()),
                       median_rank=float(np.median(v["rank"])), top10=float(np.mean(v["top10"])),
                       median_true_drop=float(np.median(v["true_drop"])), n=len(v["gain"])) for a, v in per.items()}
        out[model] = res
        lines.append(f"\n{model}: 24 image-target pairs")
        lines.append(f"{'arm':<14}{'gain vs none':>14}{'pairs >0':>10}{'median rank':>13}{'Z top-10':>10}{'true drop':>11}")
        for a, r in res.items():
            lines.append(f"{a:<14}{r['median_gain']:>14.2f}{r['pairs_gain_pos']:>7}/24{r['median_rank']:>13.1f}"
                         f"{r['top10']:>10.2f}{r['median_true_drop']:>11.2f}")
    print("\n".join(lines))
    (C.RUNS / stage / "analysis.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else "stage3"
    main(st, ["none", "text_city", "gps_knn", "geoclip_soft"] if st == "stage3b" else None)
