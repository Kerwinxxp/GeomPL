"""The cue table of this experiment: per photo, the regions the attacker judged sensitive in the first round
(shapley_groups.py).  It is what the protection step reads; nothing else decides which pixels are protected.

A cue here is a vocabulary group of the photo (or "other"), not yet split into single words (second round not run).

  python cue_table.py     -> cue_table/cue_table.json, cue_table/masks/<key>.npz (labels, names, selected)

Reader:
    from cue_table import load_table, sensitive_mask
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
from segment import RUNS  # noqa: E402
from segment import photos as photo_list  # noqa: E402

TABLE = HERE / "cue_table"
RADII = [1, 3, 10, 30, 100, 300, 1000, 3000]


def load_table(with_empty=False):
    photos = json.loads((TABLE / "cue_table.json").read_text(encoding="utf-8"))["photos"]
    return [p for p in photos if with_empty or any(c["selected"] for c in p["cues"])]


def sensitive_mask(key):
    """Union of the photo's sensitive regions, bool (H, W)."""
    d = np.load(TABLE / "masks" / f"{key}.npz")
    return np.isin(d["labels"], np.flatnonzero(d["selected"]))


def main():
    from players import load_players
    res = json.loads((RUNS / "shapley_groups.json").read_text(encoding="utf-8"))
    (TABLE / "masks").mkdir(parents=True, exist_ok=True)
    photos = []
    for p in photo_list():
        if p["key"] not in res:                               # not scored yet
            continue
        x = res[p["key"]]
        labels, names = load_players(p["key"])
        assert names == x["names"]
        np.savez_compressed(TABLE / "masks" / f"{p['key']}.npz", labels=labels, names=np.array(names),
                            selected=np.array(x["selected"], bool))
        cues = [dict(index=j, name=n, area=float(x["area"][j]),
                     evidence_nats={r: float(v) for r, v in zip(RADII, x["phi"][j])},
                     scales_passed=int(x["scales_passed"][j]), selected=bool(x["selected"][j]))
                for j, n in enumerate(names)]
        photos.append(dict(key=p["key"], image_id=p["image_id"], size=p["size"], gps=p["gps"],
                           photo_evidence_nats={r: float(v) for r, v in zip(RADII, x["total"])}, cues=cues))
    meta = dict(version="attacker-first, round 1", attacker="GeoCLIP, tau = 1.33", segmentation="vocabulary v2 (100 words) + SAM 3",
                rule="exact Shapley evidence density above the photo's average at >= 5 of 8 scales", scales_km=RADII,
                n_photos=len(photos))
    (TABLE / "cue_table.json").write_text(json.dumps(dict(meta=meta, photos=photos), indent=1), encoding="utf-8")
    sel = [sum(c["area"] for c in p["cues"] if c["selected"]) for p in photos]
    print(f"{len(photos)} photos, {sum(s > 0 for s in sel)} with sensitive regions, "
          f"{sum(c['selected'] for p in photos for c in p['cues'])} sensitive regions; "
          f"protected area: median {100 * np.median([s for s in sel if s > 0]):.0f}%, max {100 * max(sel):.0f}%")


if __name__ == "__main__":
    main()
