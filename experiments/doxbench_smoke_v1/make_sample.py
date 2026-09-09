"""Task 3 — the deterministic 20-image sample: 10 x L2 + 10 x L3.

Selection: within each level, sort the files by SHA256 of their relative path and take
the first 10.  No randomness, no seed to remember.

    python experiments/doxbench_smoke_v1/make_sample.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import dox_common as C                                   # noqa: E402

OUT = os.path.join(HERE, "sample.json")
META = os.path.join(HERE, "gallery_meta.json")
N_PER_LEVEL = 10


def main():
    rows = C.rows()
    meta = json.load(open(META, encoding="utf-8"))
    f2l = meta["file_to_label"]
    clusters = meta["clusters"]

    by_level = {"L2": [], "L3": []}
    for r in rows:
        fn = C.rel_path(r["filename"])
        lvl = C.LEVELS.get(C.folder_of(r["filename"]))
        if lvl in by_level and os.path.exists(C.image_path(fn)):
            by_level[lvl].append((C.sha_key(fn), fn, r))

    sample = []
    for lvl in ("L2", "L3"):
        picks = sorted(by_level[lvl])[:N_PER_LEVEL]
        for sha, fn, r in picks:
            lab = f2l[fn]
            sample.append({
                "file": fn,
                "level": lvl,
                "folder": C.folder_of(r["filename"]),
                "sha256": sha,
                "true_label": lab,
                "true_gps": clusters[lab]["gps"],
                "gt_gps": [float(r["latitude"]), float(r["longitude"])],
                "public": C.public_label(r["address"]),
                "cluster_size": clusters[lab]["count"],
            })

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(sample, f, ensure_ascii=False, indent=1)

    print(f"sample: {len(sample)} images "
          f"({sum(1 for s in sample if s['level']=='L2')} L2 / "
          f"{sum(1 for s in sample if s['level']=='L3')} L3)")
    for s in sample:
        print(f"  {s['level']}  {s['file']:<62} {s['public']:<22} "
              f"cluster n={s['cluster_size']}")
    labs = [s["true_label"] for s in sample]
    print(f"distinct true labels among the 20: {len(set(labs))}")
    print("->", OUT)


if __name__ == "__main__":
    main()
