"""Stage 1 metrics: how far does each conditioning arm move an attacker toward the target Z?

Per image: target log-probability gain over the null arm (all 24 null images, which do not
depend on Z, form the baseline for every Z), target rank among 150, expected distance
E_q[d(s, Z)] in km.  Medians over the 12 targets of the seed-averaged values.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

MODELS = [("georanker", "independent"), ("streetclip", "independent"), ("geoclip", "built two arms")]


def logsoftmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def main(stage="stage1"):
    gallery = json.loads(C.GALLERY.read_text(encoding="utf-8"))
    ids = [g["location_id"] for g in gallery]
    gps = np.array([g["gps"] for g in gallery])
    cond = json.loads((C.RUNS / "cond.json").read_text(encoding="utf-8"))
    targets = [t["location_id"] for t in cond["targets"]]
    out = {}
    lines = []
    for model, note in MODELS:
        z = np.load(C.RUNS / stage / f"scores_{model}.npz")
        lp = dict(zip(z["files"], logsoftmax(z["logits"])))
        null = np.array([v for f, v in lp.items() if "__none__" in f])
        res = {}
        for arm in C.ARMS:
            gain, rank, edist, top10 = [], [], [], []
            for t in targets:
                k = ids.index(t)
                rows = np.array([v for f, v in lp.items() if f.startswith(t + "__" + arm + "__")])
                d = C.haversine_km(gps[k][None], gps)
                gain.append(rows[:, k].mean() - null[:, k].mean())
                rank.append(np.mean([(r > r[k]).sum() + 1 for r in rows]))
                edist.append(np.mean([(np.exp(r) * d).sum() for r in rows]))
                top10.append(np.mean([(r > r[k]).sum() < 10 for r in rows]))
            res[arm] = dict(median_gain=float(np.median(gain)), targets_gain_pos=int((np.array(gain) > 0).sum()),
                            median_rank=float(np.median(rank)), median_expected_km=float(np.median(edist)),
                            top10_share=float(np.mean(top10)), per_target_gain=dict(zip(targets, map(float, gain))))
        out[model] = res
        lines.append(f"\n{model} ({note})")
        lines.append(f"{'arm':<14}{'median gain (nats)':>20}{'targets >0':>12}{'median rank':>13}"
                     f"{'median E[d] km':>16}{'Z in top-10':>13}")
        for arm, r in res.items():
            lines.append(f"{arm:<14}{r['median_gain']:>20.2f}{r['targets_gain_pos']:>9}/12{r['median_rank']:>13.1f}"
                         f"{r['median_expected_km']:>16.0f}{r['top10_share']:>13.2f}")
    print("\n".join(lines))
    (C.RUNS / stage / "analysis.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
