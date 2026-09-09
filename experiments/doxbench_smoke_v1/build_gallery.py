"""Task 2 — build the street-level candidate gallery from DoxBench's own ground truth.

Every one of the 500 GT points becomes a candidate; points closer than `--merge-km`
(default 0.2 km) collapse into a single labelled candidate, because at that spacing the
prompt text would be indistinguishable anyway.  The label is the *coarsened* address —
street + city + state, with unit/apartment numbers and the ZIP dropped — which is what
`georanker_belief.build_message` splices in after the GPS pair.

Outputs
  data/doxbench/gallery_dox.json            same schema as data/gallery_v2.json
  experiments/doxbench_smoke_v1/gallery_meta.json
                                            cluster members, counts, file -> true label

    python experiments/doxbench_smoke_v1/build_gallery.py
"""
import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import dox_common as C                                                   # noqa: E402
from belief_elicit.geometry import cluster_representatives, haversine_km  # noqa: E402

META = os.path.join(HERE, "gallery_meta.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge-km", type=float, default=0.2)
    args = ap.parse_args()

    rows = C.rows()
    pts = {}          # pid -> (file, lat, lon, address)
    for i, r in enumerate(rows):
        lat, lon = float(r["latitude"]), float(r["longitude"])
        pts[f"p{i:04d}"] = (C.rel_path(r["filename"]), lat, lon, r["address"])

    coords = {pid: [v[1], v[2]] for pid, v in pts.items()}
    rep = cluster_representatives(coords, args.merge_km)      # pid -> rep pid

    members = collections.defaultdict(list)
    for pid, rp in rep.items():
        members[rp].append(pid)

    # rep pid -> unique label text (disambiguate the rare coarse-label collision)
    seen = {}
    label_of = {}
    for rp in sorted(members):
        base = C.coarse_label(pts[rp][3])
        seen[base] = seen.get(base, 0) + 1
        label_of[rp] = base if seen[base] == 1 else f"{base} ({seen[base]})"

    gallery = [{"label": label_of[rp], "gps": [pts[rp][1], pts[rp][2]],
                "text": None, "ref_image": None} for rp in sorted(members)]

    # cluster radius: how far a member sits from its representative
    radii = [haversine_km(pts[rp][1], pts[rp][2], pts[m][1], pts[m][2])
             for rp, ms in members.items() for m in ms]
    counts = sorted(len(v) for v in members.values())

    file_label = {}
    for pid, (fn, _, _, _) in pts.items():
        file_label[fn] = label_of[rep[pid]]

    meta = {
        "merge_km": args.merge_km,
        "n_points": len(pts),
        "n_candidates": len(gallery),
        "collisions_disambiguated": sum(1 for b, c in seen.items() if c > 1),
        "cluster_size": {"min": counts[0], "median": counts[len(counts) // 2],
                         "max": counts[-1], "mean": sum(counts) / len(counts),
                         "singletons": sum(1 for c in counts if c == 1)},
        "max_member_offset_km": max(radii),
        "clusters": {label_of[rp]: {"gps": [pts[rp][1], pts[rp][2]],
                                    "count": len(ms),
                                    "files": sorted(pts[m][0] for m in ms),
                                    "public": C.public_label(pts[rp][3])}
                     for rp, ms in sorted(members.items())},
        "file_to_label": file_label,
    }

    with open(C.GALLERY, "w", encoding="utf-8") as f:
        json.dump(gallery, f, ensure_ascii=False, indent=1)
    with open(META, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)

    # pairwise spacing of the *candidates* (this is the resolution the attacker faces)
    g = [(e["label"], e["gps"]) for e in gallery]
    nn = []
    for i in range(len(g)):
        nn.append(min(haversine_km(*g[i][1], *g[j][1]) for j in range(len(g)) if j != i))
    nn.sort()
    print(f"gallery: {len(gallery)} candidates from {len(pts)} GT points "
          f"(merge {args.merge_km} km)")
    print(f"  cluster size: median {meta['cluster_size']['median']}, "
          f"max {meta['cluster_size']['max']}, singletons {meta['cluster_size']['singletons']}")
    print(f"  label collisions disambiguated: {meta['collisions_disambiguated']}")
    print(f"  candidate NN km: p10={nn[len(nn)//10]:.3f} median={nn[len(nn)//2]:.3f} "
          f"p90={nn[len(nn)*9//10]:.3f} max={nn[-1]:.1f}")
    print("  example labels (city/state only, privacy):",
          "; ".join(sorted({v["public"] for v in list(meta["clusters"].values())[:6]})))
    print("->", C.GALLERY)
    print("->", META)


if __name__ == "__main__":
    main()
