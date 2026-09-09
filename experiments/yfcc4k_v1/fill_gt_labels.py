"""Write `gt_label` into the YFCC4k manifests from the gallery build — `yfcc4k_v1` §4 step 4.

`scripts/update_gallery.py --gt-cache data/yfcc4k/gt_labels_cache_yfcc.json` already
resolved every pool coordinate to its `"City, Country"` label and dropped the labels that
forward-geocoding could not place.  `run_georanker_sweep` reads `gt_label` off the
manifest row (falling back to `data/gt_labels_cache.json`, which holds im2gps3k keys
only), so the label has to land in the JSONL itself.

An image whose label is absent from the gallery is **kept in the pool manifest and
reported**, not dropped: the sweep skips it with `true label not in gallery`, and the
count of such images is part of the run's provenance.

`--emit N:path` then carves the *run* manifest out of the pool: the first `N` pool rows,
still in the seeded order, whose `gt_label` is in the gallery — so the sweep skips nothing.
The 20-image pilot and the 100-image run that follows it are both cut this way, from the
same frozen pool and the same gallery, which is what makes them nested and comparable.

    python experiments/yfcc4k_v1/fill_gt_labels.py --emit 20:data/yfcc4k/subset_yfcc20.jsonl
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "data", "yfcc4k")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-cache", default=os.path.join(DATA, "gt_labels_cache_yfcc.json"))
    ap.add_argument("--gallery", default=os.path.join(DATA, "gallery_yfcc.json"))
    ap.add_argument("--subsets", nargs="+",
                    default=[os.path.join(DATA, "subset_yfcc200.jsonl")],
                    help="pool manifests to backfill gt_label into, in place")
    ap.add_argument("--emit", nargs="*", default=[], metavar="N:PATH",
                    help="carve a run manifest: the first N rows of the *first* --subsets "
                         "file whose gt_label is in the gallery, written to PATH")
    args = ap.parse_args()

    gt = json.load(open(args.gt_cache, encoding="utf-8"))
    gallery = {g["label"] for g in json.load(open(args.gallery, encoding="utf-8"))}
    print(f"gallery: {len(gallery)} labels", flush=True)

    pool = None
    for path in args.subsets:
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        n_lab, n_in = 0, 0
        for r in rows:
            lab = gt.get(f"{r['lat']:.5f},{r['lon']:.5f}")
            if lab:
                r["gt_label"] = lab
                n_lab += 1
                n_in += lab in gallery
            else:
                r.pop("gt_label", None)
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{os.path.relpath(path, ROOT)}: {len(rows)} rows, {n_lab} labelled, "
              f"{n_in} whose label is in the gallery "
              f"({len(rows) - n_in} would be skipped by the sweep)", flush=True)
        if pool is None:
            pool = rows

    eligible = [r for r in (pool or []) if r.get("gt_label") in gallery]
    for spec in args.emit:
        n_str, _, out = spec.partition(":")
        n = int(n_str)
        if not out:
            raise SystemExit(f"--emit expects N:PATH, got {spec!r}")
        out = out if os.path.isabs(out) else os.path.join(ROOT, out)
        take = eligible[:n]
        if len(take) < n:
            print(f"  [warn] only {len(take)} of the requested {n} pool rows are eligible",
                  flush=True)
        with open(out, "w", encoding="utf-8") as f:
            for r in take:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{os.path.relpath(out, ROOT)}: {len(take)} rows "
              f"(first {n} of {len(eligible)} eligible pool images, seeded order)",
              flush=True)


if __name__ == "__main__":
    main()
