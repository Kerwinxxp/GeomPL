"""Step 1 - freeze the 20-image DoxBench pilot as a pipeline-shaped subset manifest.

Reads the *already frozen* sample of `experiments/doxbench_smoke_v1/sample.json` (10 x L2
+ 10 x L3, chosen deterministically by SHA256 of the relative path) and re-expresses it in
the schema every `belief_elicit` / `cue_extract` runner expects for a `data/subset*.jsonl`
record, so that the main measurement pipeline can consume it unchanged.

PRIVACY.  The output carries the street-level ground truth (label + GPS) and therefore
lives under `data/doxbench/`, which the repository .gitignore excludes wholesale.  It is
deliberately **not** written as `data/subset*.jsonl`: `cue_extract.common.load_subsets`
globs exactly that pattern and would otherwise silently mix DoxBench ground truth into
every im2gps3k run.  Every runner reaches it through an explicit `--src` instead.

Also renders the 1036-px-long-side working copies (`data/doxbench/images1036/`) that the
smoke test scored, so the reused posteriors and the new masked scorings come off the same
pixel source.

    python experiments/doxbench_pilot20_v1/make_subset.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SMOKE = os.path.join(ROOT, "experiments", "doxbench_smoke_v1")
sys.path.insert(0, SMOKE)
sys.path.insert(0, ROOT)

from PIL import Image                                    # noqa: E402

import dox_common as C                                   # noqa: E402

SAMPLE = os.path.join(SMOKE, "sample.json")
DOX = os.path.join(ROOT, "data", "doxbench")
IMGDIR = os.path.join(DOX, "images1036")
OUT = os.path.join(DOX, "subset_dox20.jsonl")
MAX_SIDE = 1036          # identical to experiments/doxbench_smoke_v1/smoke_georanker.py
GT_COUNTRY = "United States"


def image_id_for(rec):
    """'privacy/privacy_no_people/120.jpg' + 'L2' -> 'dox_L2_120.jpg' (stable, unique)."""
    return f"dox_{rec['level']}_{os.path.basename(rec['file'])}"


def render_working_copy(rel, dst):
    """LANCZOS downscale to a 1036 px long side - the resolution the smoke test scored."""
    img = Image.open(C.image_path(rel)).convert("RGB")
    w, h = img.size
    s = MAX_SIDE / max(w, h)
    if s < 1:
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    img.save(dst, quality=95)
    return img.size


def main():
    sample = json.load(open(SAMPLE, encoding="utf-8"))
    os.makedirs(IMGDIR, exist_ok=True)

    ids, rows = set(), []
    for rec in sample:
        iid = image_id_for(rec)
        if iid in ids:
            raise ValueError(f"image_id collision: {iid} - widen the naming scheme")
        ids.add(iid)
        dst = os.path.join(IMGDIR, iid)
        size = render_working_copy(rec["file"], dst)
        lat, lon = rec["gt_gps"]
        rows.append({
            "image_id": iid,
            "path": os.path.relpath(dst, ROOT).replace("\\", "/"),
            "lat": lat, "lon": lon,
            "gps": [lat, lon],
            "gt_label": rec["true_label"],       # gallery label whose 0.2 km cluster holds this GPS
            "gt_country": GT_COUNTRY,
            "gt_code": "us",
            "level": rec["level"],
            "src_file": rec["file"],             # DoxBench-relative path (= smoke `file` key)
            "sha256": rec["sha256"],
            "public": rec["public"],             # city/state only - the report-safe form
            "cluster_size": rec["cluster_size"],
            "working_size": list(size),
        })

    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n2 = sum(1 for r in rows if r["level"] == "L2")
    print(f"wrote {len(rows)} records ({n2} L2 / {len(rows) - n2} L3) -> "
          f"{os.path.relpath(OUT, ROOT)}")
    print(f"working copies -> {os.path.relpath(IMGDIR, ROOT)} "
          f"(long side {MAX_SIDE}px, LANCZOS)")
    print(f"distinct gt_labels: {len({r['gt_label'] for r in rows})}")
    for r in rows:
        print(f"  {r['level']}  {r['image_id']:<20} {r['public']:<22} "
              f"{r['working_size'][0]}x{r['working_size'][1]}")


if __name__ == "__main__":
    main()
