"""GeoRanker (prompt variant B) full sweep: per-single-cue mPL + an accuracy health check.

For every image with maskable cues:
  score the clean image -> argmax / p_true / rank / km error / country hit;
  mask each single cue -> mPL; mask every cue -> mpl_all.
Geometry (Geo-I convention): 2 km dedup radius — merge true aliases only (Westminster <->
Greater London, 1.3 km) and keep every genuine near-neighbour pair (Beijing districts at
2.4 km+, the Paris suburbs, ...): under Geo-indistinguishability the |dllr|/d of a close
pair is the empirical epsilon, so fine-grained distinguishability is the strongest leak and
must not be merged away.
**Full distributions are persisted** (posterior + every prior): changing the geometry is
then pure post-processing, with no re-scoring.
Incremental saves: each image is written as it finishes, and a restart skips what is done.

Run: belief_elicit/.venv_gr/Scripts/python.exe -m belief_elicit.run_georanker_sweep
     [--src data/subset100_hires.jsonl]
"""
import argparse
import hashlib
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
from belief_elicit.geometry import build_geometry, haversine_km, mpl
from belief_elicit.masking import mask_solid_from_masks
from belief_elicit.results import (GALLERY, SAM3_DIR, SWEEP as OUT, image_path, load_gallery,
                                   load_subsets)

MERGE_KM = 2.0        # Geo-I convention: alias dedup only, genuine near-neighbours kept


def same_path(a, b):
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


def cue_source_metadata(cue_dir, image_id):
    path = os.path.realpath(os.path.join(cue_dir, image_id + ".json"))
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    return {"path": path, "sha256": digest}


def validate_cue_source(row, cue_dir):
    current = cue_source_metadata(cue_dir, row["image_id"])
    if row.get("cue_source") != current:
        raise ValueError(f"cue source changed or provenance missing: {row['image_id']}; use a new output")


def load_posterior_index(path):
    """A scoring-result JSON -> {key: belief dict} for every plausible key of a record.

    Accepts the shape written by `experiments/doxbench_smoke_v1/smoke_georanker.py`
    (`file` + `condition` + `belief`) as well as a sweep-shaped file (`image_id` +
    `posterior`).  Only *unmasked* records are indexed: a record is skipped when it
    carries a `condition` other than "original" or a non-null `rect`.  Every record is
    registered under its id, its path and that path's basename, so the caller can match
    on whichever of those its own manifest carries.
    """
    recs = json.load(open(path, encoding="utf-8"))
    if isinstance(recs, dict):
        recs = list(recs.values())
    idx, meta = {}, {}
    for r in recs:
        if not isinstance(r, dict):
            continue
        if r.get("condition") not in (None, "original") or r.get("rect") is not None:
            continue
        belief = r.get("belief") or r.get("posterior")
        if not belief:
            continue
        keys = [r.get("image_id"), r.get("file"), r.get("path")]
        keys += [os.path.basename(k) for k in keys if k]
        for k in keys:
            if k and k not in idx:
                idx[k] = belief
                meta[k] = {"image_size": r.get("image_size"),
                           "variant": r.get("variant"), "n_candidates": r.get("n_candidates")}
    return idx, meta


def lookup_posterior(idx, iid, row):
    """Find a stored belief for one subset row; -> (belief, matched key) or (None, None)."""
    for k in (iid, row.get("src_file"), row.get("file"), row.get("path")):
        if not k:
            continue
        for cand in (k, os.path.basename(k)):
            if cand in idx:
                return idx[cand], cand
    return None, None


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/subset100_hires.jsonl",
                    help="image manifest (JSONL); also merged into load_subsets() so that "
                         "manifests outside the data/subset*.jsonl glob are reachable")
    ap.add_argument("--variant", default="B")
    ap.add_argument("--cue-dir", default=SAM3_DIR)
    ap.add_argument("--gallery", default=GALLERY, help="candidate gallery JSON")
    ap.add_argument("--merge-km", type=float, default=MERGE_KM,
                    help="mPL geometry: alias-dedup radius in km")
    ap.add_argument("--posterior-from", default=None,
                    help="reuse the clean-image belief from an existing scoring JSON "
                         "instead of re-scoring the original; falls back to scoring "
                         "whenever an image is not found there")
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None,
                    help="score at most N images (0 = plan only, score nothing)")
    ap.add_argument("--dry-run", action="store_true",
                    help="resolve every path, gallery, cue dir and posterior source, "
                         "print the scoring plan, and exit without loading the GPU model")
    args = ap.parse_args(argv)
    args.custom_cues = not same_path(args.cue_dir, SAM3_DIR)
    args.custom_gallery = not same_path(args.gallery, GALLERY)
    custom = args.custom_cues or args.custom_gallery or args.merge_km != MERGE_KM
    if custom and (args.out is None or same_path(args.out, OUT)):
        ap.error("a custom --cue-dir/--gallery/--merge-km requires an explicit --out "
                 "distinct from the default sweep")
    args.out = args.out or OUT
    return args


def main():
    args = parse_args()
    gv = load_gallery(args.gallery)
    label_gps = {g["label"]: g["gps"] for g in gv}
    label_country = {g["label"]: g["label"].split(",")[-1].strip() for g in gv}
    labels_cache = json.load(open(os.path.join(ROOT, "data", "gt_labels_cache.json"), encoding="utf-8"))
    subset = load_subsets(extra=args.src)
    rep, clusters, dist = build_geometry(gv, merge_km=args.merge_km)
    post_idx, post_meta = ({}, {})
    if args.posterior_from:
        post_idx, post_meta = load_posterior_index(
            args.posterior_from if os.path.isabs(args.posterior_from)
            else os.path.join(ROOT, args.posterior_from))
        print(f"posterior source: {args.posterior_from} ({len(post_idx)} keys)", flush=True)

    # resume: read what is already there and skip those images
    results = []
    if os.path.exists(args.out):
        results = json.load(open(args.out, encoding="utf-8"))
        if args.custom_cues:
            for row in results:
                validate_cue_source(row, args.cue_dir)
                if row.get("variant") != args.variant:
                    raise ValueError("resumed sweep has a different or unknown variant")
        print(f"resume: 已有 {len(results)} 张,跳过它们", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    done = {r["image_id"] for r in results}

    src = args.src if os.path.isabs(args.src) else os.path.join(ROOT, args.src)
    ids = [json.loads(l)["image_id"] for l in open(src, encoding="utf-8") if l.strip()]
    plan, skipped = [], []
    for iid in ids:
        if iid in done:
            continue
        row = subset.get(iid)
        if row is None:
            skipped.append((iid, "not in any manifest")); continue
        if not os.path.exists(os.path.join(args.cue_dir, iid + ".json")):
            skipped.append((iid, "no cue record")); continue
        got = cue_masks_of(args.cue_dir, iid)
        if got is None or not got[2]:
            skipped.append((iid, "no maskable cue")); continue
        tl = row.get("gt_label") or labels_cache.get(f"{row['lat']:.5f},{row['lon']:.5f}")
        if not tl or tl not in label_gps:
            skipped.append((iid, "true label not in gallery")); continue
        m = len(got[2])
        reuse = lookup_posterior(post_idx, iid, row)[1] is not None
        plan.append({"image_id": iid, "n_cues": m, "true_label": tl,
                     "n_scorings": m + 1 if reuse else m + 2, "reuse_posterior": reuse})

    n_scorings = sum(p["n_scorings"] for p in plan)
    print(f"plan: {len(plan)} images, {sum(p['n_cues'] for p in plan)} maskable cues, "
          f"{n_scorings} scorings "
          f"({sum(1 for p in plan if p['reuse_posterior'])} posteriors reused); "
          f"gallery={os.path.relpath(os.path.abspath(args.gallery), ROOT)} "
          f"({len(gv)} labels, merge {args.merge_km} km); "
          f"cues={os.path.relpath(os.path.abspath(args.cue_dir), ROOT)}", flush=True)
    if skipped:
        print(f"skipped {len(skipped)}: " +
              ", ".join(f"{i} ({why})" for i, why in skipped[:10]), flush=True)
    if args.dry_run:
        print(f"dry-run: out={args.out}; not scoring.", flush=True)
        return
    if args.limit is not None:
        plan = plan[:args.limit]
    if not plan:
        print("nothing to score.", flush=True)
        return
    from belief_elicit.georanker_belief import score_labels

    t0 = time.time()
    for n, p in enumerate(plan, 1):
        iid, tl = p["image_id"], p["true_label"]
        source_metadata = cue_source_metadata(args.cue_dir, iid)
        cues, cats, cmasks, (W, H) = cue_masks_of(args.cue_dir, iid)
        img = Image.open(image_path(subset[iid])).resize((W, H)).convert("RGB")

        post, post_src = lookup_posterior(post_idx, iid, subset[iid])
        if post is None:
            post, _ = score_labels(img, gv, variant=args.variant, batch_size=4)
            post_src = None
        else:
            post = {g["label"]: float(post[g["label"]]) for g in gv if g["label"] in post}
            if len(post) != len(gv):
                raise ValueError(f"{iid}: reused posterior does not cover the gallery "
                                 f"({len(post)}/{len(gv)} labels)")
            sz = (post_meta.get(post_src) or {}).get("image_size")
            if sz and list(sz) != [W, H]:
                print(f"  [warn] {iid}: reused posterior was scored at {sz[0]}x{sz[1]}, "
                      f"masked views are {W}x{H}", flush=True)
        arg = max(post, key=post.get)
        glat, glon = subset[iid]["lat"], subset[iid]["lon"]
        km_err = haversine_km(glat, glon, label_gps[arg][0], label_gps[arg][1])
        srt = sorted(post, key=post.get, reverse=True)

        per_cue = []
        for name, cat, u in zip(cues, cats, cmasks):
            pri, _ = score_labels(mask_solid_from_masks(img, [u]), gv, variant=args.variant,
                                  batch_size=4)
            per_cue.append({"cue": name, "category": cat,
                            "cov": float(u.sum() / (W * H)),
                            "p_true_masked": pri.get(tl, 0.0),
                            "mpl": mpl(pri, post, rep, clusters, dist),
                            "prior": pri})                       # full distribution persisted
        uall = np.zeros((H, W), bool)
        for u in cmasks:
            uall |= u
        pri, _ = score_labels(mask_solid_from_masks(img, [uall]), gv, variant=args.variant,
                              batch_size=4)
        if cue_source_metadata(args.cue_dir, iid) != source_metadata:
            raise ValueError(f"cue source changed during scoring: {iid}")
        results.append({"image_id": iid, "true_label": tl,
                        "cue_source": source_metadata, "variant": args.variant,
                        "gt_country": subset[iid].get("gt_country"),
                        "argmax": arg, "p_true": post.get(tl, 0.0),
                        "rank_true": srt.index(tl) + 1, "km_error": km_err,
                        "country_hit": label_country.get(arg) == subset[iid].get("gt_country"),
                        "n_cues": len(cues), "per_cue": per_cue,
                        "p_true_allmask": pri.get(tl, 0.0),
                        "mpl_all": mpl(pri, post, rep, clusters, dist),
                        "posterior": post, "prior_allmask": pri,   # full distributions persisted
                        "posterior_from": post_src,
                        "gallery": os.path.relpath(os.path.abspath(args.gallery), ROOT),
                        "merge_km": args.merge_km})
        json.dump(results, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        el = time.time() - t0
        print(f"[{n}/{len(plan)}] {tl.split(',')[0][:16]:16s} p_true={post.get(tl,0):.3f} "
              f"rank={srt.index(tl)+1:3d} km={km_err:6.0f} cues={len(cues)} "
              f"({el/60:.0f}min, 完成 {len(results)})", flush=True)

    km = np.array([r["km_error"] for r in results])
    print(f"\n=== GeoRanker 精度体检 ({len(results)} 图) ===")
    for thr, name in [(1, "street<1km"), (25, "city<25km"), (200, "region<200km"),
                      (750, "country<750km"), (2500, "continent<2500km")]:
        print(f"  {name:18s}: {(km<=thr).mean()*100:5.1f}%")
    print(f"  国家命中率: {np.mean([r['country_hit'] for r in results])*100:.1f}%")
    print(f"  p_true 中位: {np.median([r['p_true'] for r in results]):.3f}")
    print("saved", args.out)


if __name__ == "__main__":
    main()
