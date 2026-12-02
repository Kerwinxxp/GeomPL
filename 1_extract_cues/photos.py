"""The photo list of this experiment.

First 48: the photos of the cue-scale experiment (D:/GeoBayes_runs/cue_scale_pilot_20261005/plan.json).  They
are the photos of data/subset200_hires.jsonl that had at least 3 usable LLM cues, in SHA-256 order of the id.

Extension (2026-10-12, asked by the user: about 100 photos): the attacker-first pipeline does not use LLM cues,
so that condition is dropped.  The next photos are taken from the same pool in the same SHA-256 order, skipping
the 48 already in, until N_TOTAL.  No attacker score, segmentation or result is looked at.

Extension to 200 (2026-10-18, asked by the user): N_TOTAL = 200, i.e. the whole pool.  The first 100 come out exactly
as before (same order); the 100 added are batch 3.  Originals already on disk are not rewritten.  Frame size and the
original at that size are produced as in the cue-scale experiment (SAM 3 frame, bicubic resize).

Top-up (2026-10-19, asked by the user): 21 of the 200 have no sensitive region, so the plan is extended with batch 4
until 200 photos have one: the usable candidates of topup_fetch.py (frozen candidate order of 2026-09-15, outside the
pool), in order, the first N_TOPUP of them; N_TOPUP is the stopping point defined in topup_fetch.py.  Frame = the
same smart_resize the SAM 3 extraction applied to every earlier photo (checked: it reproduces all 200 frames).

Writes RUNS/plan.json (key, image_id, path, size, gps, batch) and RUNS/originals/<key>.png.
Readers: segment.photos(), segment.original(key).

  python photos.py
"""
import json
import shutil
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
import common as C  # noqa: E402

from segment import RUNS, SRC  # noqa: E402

N_TOTAL = 200
N_BATCH2 = 100                                                      # plan size after batch 2
N_TOPUP = int(sys.argv[1]) if len(sys.argv) > 1 else 22             # batch 4 size = stopping point (topup_stop.py, 2026-10-19)


def main():
    (RUNS / "originals").mkdir(parents=True, exist_ok=True)
    old = json.loads((SRC / "plan.json").read_text(encoding="utf-8"))
    plan = [dict(key=p["key"], image_id=p["image_id"], path=p["path"], size=p["size"], gps=p["gps"], batch=1) for p in old]
    for p in plan:
        dst = RUNS / "originals" / f"{p['key']}.png"
        if not dst.exists():
            shutil.copyfile(SRC / "render" / p["key"] / "original.png", dst)
    recs = {json.loads(l)["image_id"]: json.loads(l) for l in C.IMAGES.read_text(encoding="utf-8").splitlines()}
    sizes = json.loads((C.ROOT / "data/image_sizes.json").read_text(encoding="utf-8"))   # frame size of every pool photo
    have = {p["image_id"] for p in plan}
    keys = {p["key"] for p in plan}
    for iid in C.sha_order(list(recs), "cue_scale_pilot"):
        if len(plan) == N_TOTAL:
            break
        if iid in have:
            continue
        r, key = recs[iid], iid.split("_")[0]
        assert key not in keys, key
        W, H = sizes[iid]
        dst = RUNS / "originals" / f"{key}.png"
        if not dst.exists():
            img = Image.open(C.ROOT / r["path"]).convert("RGB")
            if img.size != (W, H):
                img = img.resize((W, H), Image.BICUBIC)
            img.save(dst)
        plan.append(dict(key=key, image_id=iid, path=str(C.ROOT / r["path"]), size=[W, H], gps=[r["lat"], r["lon"]],
                         batch=2 if len(plan) < N_BATCH2 else 3))
        keys.add(key)
    from imaging import smart_resize_dims
    usable = [r for r in json.loads((RUNS / "topup_candidates.json").read_text(encoding="utf-8")) if r["status"] == "usable"]
    assert len(usable) >= N_TOPUP, (len(usable), N_TOPUP)
    for r in usable[:N_TOPUP]:
        iid, key = r["image_id"], r["image_id"].split("_")[0]
        assert iid not in have and key not in keys, key
        src = C.ROOT / "data/sample_images" / iid
        img = Image.open(src).convert("RGB")
        W, H = smart_resize_dims(img.width, img.height)
        dst = RUNS / "originals" / f"{key}.png"
        if not dst.exists():
            (img if img.size == (W, H) else img.resize((W, H), Image.BICUBIC)).save(dst)
        plan.append(dict(key=key, image_id=iid, path=str(src), size=[W, H], gps=[r["lat"], r["lon"]], batch=4))
        keys.add(key)
    (RUNS / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    print(len(plan), "photos:", sum(p["batch"] == 1 for p in plan), "from the cue-scale experiment,",
          sum(p["batch"] == 2 for p in plan), "in batch 2,", sum(p["batch"] == 3 for p in plan), "in batch 3,",
          sum(p["batch"] == 4 for p in plan), "in batch 4")


if __name__ == "__main__":
    main()
