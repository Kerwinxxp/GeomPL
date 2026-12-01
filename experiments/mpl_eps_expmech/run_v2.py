"""Render + score for experiments C and B (v2 cues), same mechanism and job design as E1.

  c1  C: protect only the selected concentrated cue set of each confirmed image (select_c.py --mode geo)
  b1  B (control): protect the union of ALL v2 local cues of the same images (~whole image)
Images: the selected images in a fixed SHA256 order of "C|image_id"; the first n are used by both.
Prompt: descriptors of the region's categories (by area share, at most two), see render.prompt_mixed.
Jobs per image (as E1): original, erase x2, every city of C seed 0, the 10 nearest cities seeds 1-2.
Output: RUNS/<stage>/<selected|allcues>/ (jobs.json, renders/, scores.jsonl)
Run: <py3.12> experiments/mpl_eps_expmech/run_v2.py --stage c1 --n 10
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime  # noqa: E402

runtime.activate("georanker")

import numpy as np  # noqa: E402

import data  # noqa: E402
from run import E1_EXTRA_SEEDS, E1_NEAR, score_phase, stable_int  # noqa: E402
from scores import release_path  # noqa: E402

SLUG = {"c1": "selected", "b1": "allcues"}


def selected_images():
    sel = json.loads((runtime.RUNS / "c_select_geo" / "selection.json").read_text(encoding="utf-8"))
    rows = [v for v in sel.values() if v["selected"] and v.get("confirmed")]      # GeoRanker-only rule
    return sorted(rows, key=lambda v: hashlib.sha256(f"C|{v['image_id']}".encode()).hexdigest())


def region_and_keys(stage, item, rec):
    """-> (raw protected mask, descriptor keys by area share)."""
    from extract_v2_greedy import cue_list
    from render import V2_DESC, protected_region
    cues = cue_list(rec)
    idx = item["cues"] if stage == "c1" else list(range(len(cues)))
    raw = np.zeros_like(cues[0]["raw"])
    share = {}
    for i in idx:
        raw |= cues[i]["raw"]
        k = V2_DESC.get(cues[i]["category"], "commercial")
        share[k] = share.get(k, 0) + int(cues[i]["raw"].sum())
    return protected_region(raw), sorted(share, key=lambda k: -share[k])


def build_jobs(n):
    g = data.geometry()
    out = []
    for v in selected_images()[:n]:
        L = v["gt_cluster"]
        near = [int(i) for i in np.argsort(g["D_km"][L], kind="stable")[:E1_NEAR]]
        cities = list(range(len(g["clusters"])))
        jobs = ([("original", 0)] + [("erase", s) for s in (0, 1)] + [(c, 0) for c in cities]
                + [(c, s) for c in near for s in E1_EXTRA_SEEDS])
        out.append(dict(image_id=v["image_id"], gt_label=v["gt_label"], gt_cluster=L, cues=v["cues"],
                        cities=cities, seeds=[0], jobs=[list(j) for j in jobs]))
    return out


def render_phase(stage, plan, out):
    import torch
    from render import Renderer, prompt_mixed
    clusters = data.geometry()["clusters"]
    images = {r["image_id"]: r for r in data.load_images()}
    renderer = None
    for item in plan:
        todo = [(t, s) for t, s in item["jobs"]
                if t != "original" and not release_path(out, item["image_id"], t, s).exists()]
        if not todo:
            continue
        renderer = renderer or Renderer()
        rec = images[item["image_id"]]
        img = data.load_image(rec)
        region, keys = region_and_keys(stage, item, rec)
        item["mask_frac"] = float(region.mean())
        item["prompt_keys"] = keys
        release_path(out, item["image_id"], 0, 0).parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        for target, seed in todo:
            city = None if target == "erase" else clusters[target]
            rel = renderer.render(img, region, None, city, stable_int(item["image_id"], stage, target, seed),
                                  prompt=prompt_mixed(keys, city))
            p = release_path(out, item["image_id"], target, seed)
            tmp = p.with_suffix(".tmp.png")
            rel.save(tmp)
            tmp.replace(p)
        print(f"render {item['gt_label'][:24]}: {len(todo)} in {time.time() - t0:.0f}s (region {region.mean():.3f}, "
              f"keys {keys})", flush=True)
    if renderer is not None:
        del renderer
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=list(SLUG), required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--phase", choices=["render", "score", "all"], default="all")
    args = ap.parse_args()
    out = runtime.RUNS / args.stage / SLUG[args.stage]
    (out / "renders").mkdir(parents=True, exist_ok=True)
    plan = build_jobs(args.n)
    jobs_path = out / "jobs.json"
    if jobs_path.exists():
        old = [p["image_id"] for p in json.loads(jobs_path.read_text(encoding="utf-8"))["images"]]
        k = min(len(old), len(plan))
        if old[:k] != [p["image_id"] for p in plan][:k]:
            raise RuntimeError("job plan changed; use a new output directory")
    if args.phase in ("render", "all"):
        render_phase(args.stage, plan, out)
    for item in plan:                                  # region share for analysis (cheap to recompute)
        if "mask_frac" not in item:
            rec = next(r for r in data.load_images() if r["image_id"] == item["image_id"])
            item["mask_frac"] = float(region_and_keys(args.stage, item, rec)[0].mean())
    jobs_path.write_text(json.dumps(dict(stage=args.stage, category=SLUG[args.stage], images=plan),
                                    ensure_ascii=False, indent=1), encoding="utf-8")
    if args.phase in ("score", "all"):
        score_phase(plan, out)
    print("done", out, flush=True)


if __name__ == "__main__":
    main()
