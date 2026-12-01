"""Stage 2 metrics on the full released images: target probability and rank (fake location Z),
true-location probability, per arm and region type, seed-averaged; compared with the previous
FLUX reference outputs, B and the original (evaluation only)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

TRUE = {"holdout01": "loc_0103", "holdout02": "loc_0085"}
GROUPS = [("holdout01", "loc_0080", "New York"), ("holdout01", "loc_0092", "Rome"), ("holdout02", "loc_0015", "Bangkok")]
ARMS = ["flux_context", "flux_object"] + [f"{a}-{k}" for k in ("sil", "box") for a in C.ARMS]


def logsoftmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def main():
    ids = [g["location_id"] for g in json.loads(C.GALLERY.read_text(encoding="utf-8"))]
    out, lines = {}, []
    for model in ("georanker", "streetclip", "geoclip"):
        z = np.load(C.RUNS / "stage2" / f"scores_{model}.npz")
        lp = dict(zip(z["files"], logsoftmax(z["logits"])))
        lines.append(f"\n{model}: target P % (rank) for each fake location; true-location P % in brackets")
        hdr = f"{'arm':<20}" + "".join(f"{n:>26}" for _, _, n in GROUPS)
        lines.append(hdr)
        res = {}
        for arm in ["B", "original"] + ARMS:
            cells = []
            for case, loc, name in GROUPS:
                if arm in ("B", "original"):
                    rows = [lp[f"{case}__{arm}__ref.png"]]
                else:
                    rows = [v for f, v in lp.items() if f.startswith(f"{case}_{loc}__{arm}__")]
                k, kt = ids.index(loc), ids.index(TRUE[case])
                p = float(np.mean([np.exp(r[k]) for r in rows]) * 100)
                rank = float(np.median([(r > r[k]).sum() + 1 for r in rows]))
                pt = float(np.mean([np.exp(r[kt]) for r in rows]) * 100)
                res.setdefault(arm, {})[f"{case}_{loc}"] = dict(target_p=p, target_rank=rank, true_p=pt, n=len(rows))
                cells.append(f"{p:7.2f} ({rank:5.0f}) [{pt:5.1f}]")
            lines.append(f"{arm:<20}" + "".join(f"{c:>26}" for c in cells))
        out[model] = res
    print("\n".join(lines))
    (C.RUNS / "stage2" / "analysis.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
