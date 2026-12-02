"""Top-up to 200 photos with sensitive regions (asked by the user 2026-10-19; download approved the same day).

Why: of the 200 photos of the pool, 21 have no sensitive region (first-round rule of shapley_groups.py), so mechanism A
runs on 179.  The user asked for 200 photos with sensitive regions.

Rule, fixed before any new photo is looked at:
  order      the frozen candidate order of 2026-09-15 (data/im2gps3k_effective200_20260915/candidate_order.json):
             the 2,797 im2gps3k photos outside the pool, by SHA-256 of a fixed prefix + image id.  No attacker score
             or content is used to order or pick candidates.
  usable     the photo can be fetched from Flickr at _b (1024 px), else _c (800), else the original-size link (500),
             as for the pool (scripts/fetch_hires50.py), and is not a placeholder (redirect to an "unavailable"
             image, or shorter side below 200 px).  Ranks 1-17 were tried on 2026-09-15 (selection.json): 11 usable,
             already in data/sample_images, 6 unavailable; their record is kept as it is.  Ranks 18 onwards are
             tried now.
  photos     the usable candidates in order become batch 4 of photos.py; every step after that is the main line
             unchanged (frame = smart_resize of the image, as for every earlier photo).
  stop       batch 4 is the shortest prefix of the usable candidates with which 200 photos of the plan have at
             least one sensitive region.  Photos of batch 4 without a sensitive region stay in the plan and in the
             first-round statistics.  Candidates processed beyond the stopping point are left out of the plan and
             their files moved aside (RUNS/beyond_stop); nothing about them is reported.

  python topup_fetch.py N     try ranks from 18 on until N usable candidates exist in total (ranks 1-17 included)
RESULT (2026-10-19): ranks 1-42 tried (25 downloads, ranks 18-42; 15 usable), 26 usable in all.  Stop at the 22nd
usable candidate (rank 35): plan 222 photos, 200 with sensitive regions (459 regions); 1 of the 22 in batch 4
has none.  4 processed beyond the stop moved to RUNS/beyond_stop.  The earlier 200 photos' files are unchanged
(md5 of 9,055 files; cue-table masks by array content).

Writes RUNS/topup_candidates.json: [{rank, image_id, lat, lon, status: usable | unavailable, size_tag, tried}].
"""
import io
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
ROOT = HERE.parent
from segment import RUNS  # noqa: E402

EFF = ROOT / "data/im2gps3k_effective200_20260915"
IMG_DIR = ROOT / "data/sample_images"
OUT = RUNS / "topup_candidates.json"
UA = {"User-Agent": "GeoBayes-research/0.1 (academic)"}


def fetch(iid):
    """-> size tag ('_b', '_c', 'orig') or None.  Writes data/sample_images/<iid>."""
    m = re.match(r"(\d+)_([0-9a-f]+)_(\d+)_(.+)\.jpg", iid)
    if not m:
        return None
    pid, secret, server, _ = m.groups()
    base = f"https://live.staticflickr.com/{server}/{pid}_{secret}"
    for tag in ("_b", "_c", ""):
        try:
            r = urllib.request.urlopen(urllib.request.Request(f"{base}{tag}.jpg", headers=UA), timeout=25)
            if "unavailable" in r.geturl():
                continue
            data = r.read()
            im = Image.open(io.BytesIO(data))
            im.load()
            if min(im.size) < 200:
                continue
            (IMG_DIR / iid).write_bytes(data)
            return tag or "orig"
        except Exception:
            continue
    return None


def main(n):
    order = json.loads((EFF / "candidate_order.json").read_text(encoding="utf-8"))["candidates"]
    old = {a["image_id"]: a for a in json.loads((EFF / "selection.json").read_text(encoding="utf-8"))["attempts"]}
    rec = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else []
    done = {r["image_id"] for r in rec}
    for rank, c in enumerate(order, 1):
        if sum(r["status"] == "usable" for r in rec) >= n:
            break
        iid = c["image_id"]
        if iid in done:
            continue
        if iid in old:                                        # tried on 2026-09-15: record kept
            ok = old[iid]["status"] == "accepted"
            assert not ok or (IMG_DIR / iid).exists(), iid
            rec.append(dict(rank=rank, image_id=iid, lat=c["lat"], lon=c["lon"], status="usable" if ok else "unavailable",
                            size_tag="2026-09-15", tried="2026-09-15"))
        else:
            assert old and rank > len(old), (rank, iid)
            tag = fetch(iid)
            rec.append(dict(rank=rank, image_id=iid, lat=c["lat"], lon=c["lon"], status="usable" if tag else "unavailable",
                            size_tag=tag, tried=time.strftime("%Y-%m-%d")))
            print(f"rank {rank}: {'usable ' + tag if tag else 'unavailable'}", flush=True)
            time.sleep(1)
        OUT.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(len(rec), "candidates tried,", sum(r["status"] == "usable" for r in rec), "usable")


if __name__ == "__main__":
    main(int(sys.argv[1]))
