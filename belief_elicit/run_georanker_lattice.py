"""Complete the full subset lattice for the 3-5 cue images (needed for exact Shapley).

The sweep covers: clean image, every single cue masked, every cue masked (with the full
distributions). This script fills in the intermediate subsets (2 <= |S| <= m-1), after which
every multi-cue image has all 2^m - 1 values of v(S).
It matches the sweep exactly: same gallery / geometry (2 km), same masking order (the cue
order is asserted identical), and it reuses the posterior stored by the sweep (the meter is
deterministic). Incremental saves + resume.

Run: belief_elicit/.venv_gr/Scripts/python.exe -m belief_elicit.run_georanker_lattice
"""
import argparse
import itertools
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
from PIL import Image

from belief_elicit.cues import cue_masks_of
from belief_elicit.geometry import build_geometry, mpl
from belief_elicit.run_georanker_sweep import same_path, cue_source_metadata, validate_cue_source
from belief_elicit.masking import mask_solid_from_masks
from belief_elicit.results import (GALLERY, LATTICE as OUT, SAM3_DIR, SWEEP, by_image,
                                   image_path, load_gallery, load_subsets, load_sweep)

MERGE_KM = 2.0


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cue-dir", default=SAM3_DIR)
    ap.add_argument("--sweep", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--src", default=None,
                    help="extra image manifest (JSONL) merged into load_subsets(), for "
                         "manifests outside the data/subset*.jsonl glob")
    ap.add_argument("--gallery", default=GALLERY, help="candidate gallery JSON")
    ap.add_argument("--merge-km", type=float, default=MERGE_KM,
                    help="mPL geometry: alias-dedup radius in km")
    ap.add_argument("--dry-run", action="store_true",
                    help="resolve inputs, print the scoring plan, and exit without the GPU model")
    args = ap.parse_args(argv)
    args.custom_cues = not same_path(args.cue_dir, SAM3_DIR)
    args.custom_gallery = not same_path(args.gallery, GALLERY)
    custom = args.custom_cues or args.custom_gallery or args.merge_km != MERGE_KM
    if custom and (args.out is None or same_path(args.out, OUT)):
        ap.error("a custom --cue-dir/--gallery/--merge-km requires an explicit --out "
                 "distinct from the default lattice")
    if custom and (args.sweep is None or same_path(args.sweep, SWEEP)):
        ap.error("a custom --cue-dir/--gallery/--merge-km requires an explicit --sweep "
                 "distinct from the default sweep")
    args.out = args.out or OUT
    args.sweep = args.sweep or SWEEP
    if same_path(args.out, args.sweep):
        ap.error("--out must differ from --sweep")
    return args


def main():
    args = parse_args()
    score_labels = None
    if not args.dry_run:
        from belief_elicit.georanker_belief import score_labels
    gv = load_gallery(args.gallery)
    rep, clusters, dist = build_geometry(gv, merge_km=args.merge_km)
    subset = load_subsets(extra=args.src)
    if args.dry_run and not os.path.exists(args.sweep):
        # plan straight off the cue records: this is what the orchestrator needs to size
        # the run *before* the sweep that will feed it has been launched.
        from belief_elicit.cues import cue_masks_of as _cm
        src = args.src or ""
        src = src if os.path.isabs(src) else os.path.join(ROOT, src)
        ids = ([json.loads(l)["image_id"] for l in open(src, encoding="utf-8") if l.strip()]
               if args.src else sorted(subset))
        sweep = {}
        for iid in ids:
            if not os.path.exists(os.path.join(args.cue_dir, iid + ".json")):
                continue
            got = _cm(args.cue_dir, iid)
            if got and got[2]:
                sweep[iid] = {"image_id": iid, "n_cues": len(got[2])}
        print(f"[dry-run] sweep {args.sweep} absent - planning from the cue records "
              f"({len(sweep)} images)", flush=True)
    else:
        sweep = by_image(load_sweep(args.sweep))
    if args.custom_cues and not args.dry_run:
        if not sweep:
            raise ValueError("custom sweep is missing or empty")
        for row in sweep.values():
            validate_cue_source(row, args.cue_dir)

    done = {}
    if os.path.exists(args.out):
        for r in json.load(open(args.out, encoding="utf-8")):
            if args.custom_cues:
                validate_cue_source(r, args.cue_dir)
            done[r["image_id"]] = r
        print(f"resume: 已有 {len(done)} 张(可能部分完成)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    targets = [r for r in sweep.values() if r["n_cues"] >= 3]
    total_scorings = sum(2 ** r["n_cues"] - 2 - r["n_cues"] for r in targets)
    have_scorings = sum(len(r.get("combos", [])) for r in done.values())
    print(f"待补 {len(targets)} 张(m>=3),共 {total_scorings} 次打分"
          f"(已完成 {have_scorings});gallery="
          f"{os.path.relpath(os.path.abspath(args.gallery), ROOT)} ({len(gv)} labels, "
          f"merge {args.merge_km} km);cues="
          f"{os.path.relpath(os.path.abspath(args.cue_dir), ROOT)}", flush=True)
    if args.dry_run:
        by_m = {}
        for r in targets:
            by_m[r["n_cues"]] = by_m.get(r["n_cues"], 0) + 1
        print("  m distribution: " + ", ".join(f"m={m}: {n} img x {2**m-2-m}"
                                               for m, n in sorted(by_m.items())), flush=True)
        print(f"dry-run: sweep={args.sweep} out={args.out}; not scoring.", flush=True)
        return

    t0 = time.time()
    n_done_scorings = 0
    for r in sorted(targets, key=lambda x: x["n_cues"]):
        iid = r["image_id"]
        m = r["n_cues"]
        source_metadata = cue_source_metadata(args.cue_dir, iid)
        cues, _cats, masks, (W, H) = cue_masks_of(args.cue_dir, iid)
        assert [c for c in cues] == [pc["cue"] for pc in r["per_cue"]], \
            f"cue 顺序不一致: {iid}"
        img = Image.open(image_path(subset[iid])).resize((W, H)).convert("RGB")
        tl = r["true_label"]
        post = r["posterior"]                       # reuse the sweep posterior (deterministic)

        rec_out = done.get(iid, {"image_id": iid, "true_label": tl, "n_cues": m,
                                 "cue_source": source_metadata,
                                 "cue_names": cues, "merge_km": args.merge_km,
                                 "gallery": os.path.relpath(os.path.abspath(args.gallery), ROOT),
                                 "combos": []})
        have = {tuple(c["subset"]) for c in rec_out["combos"]}
        need = [S for size in range(2, m)
                for S in itertools.combinations(range(m), size)
                if S not in have]
        if not need:
            done[iid] = rec_out; continue

        for S in need:
            u = np.zeros((H, W), bool)
            for k in S:
                u |= masks[k]
            pri, _ = score_labels(mask_solid_from_masks(img, [u]), gv, variant=r.get("variant", "B"),
                                  batch_size=4)
            if cue_source_metadata(args.cue_dir, iid) != source_metadata:
                raise ValueError(f"cue source changed during scoring: {iid}")
            rec_out["cue_source"] = source_metadata
            rec_out["combos"].append({"subset": list(S),
                                      "cov": float(u.sum() / (W * H)),
                                      "p_true": pri.get(tl, 0.0),
                                      "mpl": mpl(pri, post, rep, clusters, dist),
                                      "prior": pri})
            done[iid] = rec_out
            json.dump(list(done.values()), open(args.out, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=1)
            n_done_scorings += 1
            el = time.time() - t0
            eta = el / n_done_scorings * (total_scorings - n_done_scorings) / 60
            print(f"[{n_done_scorings}/{total_scorings}] {tl.split(',')[0][:14]:14s} "
                  f"S={list(S)} mPL={rec_out['combos'][-1]['mpl']:.3f} "
                  f"({el/60:.0f}min, 剩~{eta:.0f}min)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
