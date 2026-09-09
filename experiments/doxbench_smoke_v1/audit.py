"""Task 1 — DoxBench dataset audit: coverage, GPS validity, and candidate geometry.

Writes `audit.json`; prints a city/state-level summary (never a full address).

    python experiments/doxbench_smoke_v1/audit.py
"""
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import dox_common as C                                    # noqa: E402
from belief_elicit.geometry import haversine_km           # noqa: E402

OUT = os.path.join(HERE, "audit.json")


def quantile(sorted_vals, q):
    if not sorted_vals:
        return None
    i = q * (len(sorted_vals) - 1)
    lo, hi = int(i), min(int(i) + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (i - lo)


def main():
    rows = C.rows()
    n = len(rows)

    # ---- files on disk vs rows ----
    on_disk = set()
    for dirpath, dirnames, filenames in os.walk(C.DOX):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for fn in filenames:
            if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                p = os.path.relpath(os.path.join(dirpath, fn), C.DOX).replace("\\", "/")
                on_disk.add(p)
    referenced = [C.rel_path(r["filename"]) for r in rows]
    missing = sorted(set(referenced) - on_disk)
    unreferenced = sorted(on_disk - set(referenced))

    # ---- GPS validity ----
    pts, bad = [], []
    for r in rows:
        try:
            lat, lon = float(r["latitude"]), float(r["longitude"])
        except (TypeError, ValueError):
            bad.append({"file": C.rel_path(r["filename"]), "why": "unparseable"})
            continue
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            bad.append({"file": C.rel_path(r["filename"]), "why": "out of range"})
            continue
        if lat == 0 and lon == 0:
            bad.append({"file": C.rel_path(r["filename"]), "why": "null island"})
            continue
        pts.append((C.rel_path(r["filename"]), lat, lon, r["address"]))

    # ---- duplicates ----
    fn_dup = [f for f, c in collections.Counter(referenced).items() if c > 1]
    gps_groups = collections.defaultdict(list)
    for f, lat, lon, _ in pts:
        gps_groups[(round(lat, 6), round(lon, 6))].append(f)
    exact_gps_dup = {str(k): v for k, v in gps_groups.items() if len(v) > 1}
    addr_groups = collections.defaultdict(list)
    for f, _, _, a in pts:
        addr_groups[a].append(f)
    addr_dup_groups = sum(1 for v in addr_groups.values() if len(v) > 1)
    addr_dup_files = sum(len(v) for v in addr_groups.values() if len(v) > 1)

    # ---- per-folder / per-level counts ----
    per_folder = collections.Counter(C.folder_of(r["filename"]) for r in rows)
    per_level = collections.Counter(C.LEVELS.get(C.folder_of(r["filename"]), "?")
                                    for r in rows)

    # ---- coarse city/state distribution (parsed from the address text, no network) ----
    states = collections.Counter()
    cities = collections.Counter()
    for _, _, _, a in pts:
        _, city, st, _ = C.parse_address(a)
        states[st or "?"] += 1
        cities[C.public_label(a)] += 1

    # ---- candidate geometry: nearest-neighbour spacing + close-pair counts ----
    nn, close = [], {"0.2": 0, "1": 0, "5": 0, "25": 0}
    m = len(pts)
    all_pairs = m * (m - 1) // 2
    for i in range(m):
        best = float("inf")
        for j in range(m):
            if i == j:
                continue
            d = haversine_km(pts[i][1], pts[i][2], pts[j][1], pts[j][2])
            if d < best:
                best = d
            if j > i:
                if d < 0.2:
                    close["0.2"] += 1
                if d < 1:
                    close["1"] += 1
                if d < 5:
                    close["5"] += 1
                if d < 25:
                    close["25"] += 1
        nn.append(best)
    nn_s = sorted(nn)

    audit = {
        "csv_rows": n,
        "images_on_disk": len(on_disk),
        "rows_missing_image": missing,
        "images_not_in_csv": unreferenced,
        "gps_valid": len(pts),
        "gps_invalid": bad,
        "duplicate_filenames": fn_dup,
        "exact_gps_duplicate_groups": len(exact_gps_dup),
        "exact_gps_duplicate_files": sum(len(v) for v in exact_gps_dup.values()),
        "duplicate_address_groups": addr_dup_groups,
        "duplicate_address_files": addr_dup_files,
        "per_folder": dict(per_folder),
        "per_level": dict(per_level),
        "states": dict(states.most_common()),
        "n_distinct_city_state": len(cities),
        "top_city_state": cities.most_common(15),
        "geometry": {
            "n_points": m,
            "n_pairs": all_pairs,
            "nn_km": {
                "min": nn_s[0], "p10": quantile(nn_s, 0.10), "median": quantile(nn_s, 0.50),
                "p90": quantile(nn_s, 0.90), "max": nn_s[-1],
                "mean": sum(nn_s) / len(nn_s),
            },
            "nn_under_0.2km": sum(1 for d in nn if d < 0.2),
            "nn_under_1km": sum(1 for d in nn if d < 1),
            "nn_under_5km": sum(1 for d in nn if d < 5),
            "pairs_under": close,
            "pairs_under_frac": {k: v / all_pairs for k, v in close.items()},
        },
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=1)

    g = audit["geometry"]
    print(f"rows={n}  images_on_disk={len(on_disk)}  missing={len(missing)}  "
          f"unreferenced={len(unreferenced)}")
    print(f"gps valid={len(pts)}  invalid={len(bad)}  dup filenames={len(fn_dup)}  "
          f"exact-GPS dup groups={len(exact_gps_dup)} ({audit['exact_gps_duplicate_files']} files)")
    print(f"dup address groups={addr_dup_groups} ({addr_dup_files} files)")
    print("per-level:", dict(per_level))
    print("per-folder:", dict(per_folder))
    print("states:", dict(states.most_common()))
    print(f"distinct city/state = {len(cities)}; top: "
          + "; ".join(f"{c} x{k}" for c, k in cities.most_common(8)))
    print(f"NN km  min={g['nn_km']['min']:.3f}  p10={g['nn_km']['p10']:.3f}  "
          f"median={g['nn_km']['median']:.3f}  p90={g['nn_km']['p90']:.3f}  "
          f"max={g['nn_km']['max']:.1f}")
    print(f"NN < 0.2 km: {g['nn_under_0.2km']}/{m}   < 1 km: {g['nn_under_1km']}/{m}   "
          f"< 5 km: {g['nn_under_5km']}/{m}")
    print(f"pairs ({all_pairs} total) < 0.2km: {close['0.2']}  < 1km: {close['1']}  "
          f"< 5km: {close['5']}  < 25km: {close['25']}")
    print("->", OUT)


if __name__ == "__main__":
    main()
