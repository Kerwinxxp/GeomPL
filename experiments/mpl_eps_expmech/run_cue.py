"""Per-cue releases: the mechanism applied to ONE cue at a time (stage k1).

For each chosen experiment-C image and each cue of its protected set, only that cue's region (dilated) is
re-rendered "as at c'"; everything else, including the image's other cues, stays original. Jobs per (image, cue)
as in C: original, location-free erase x2, every city seed 0, the 10 nearest cities seeds 1-2.
Each (image, cue) is stored as its own entry with the pseudo id "<stem>__cue<k>.jpg" so scores.load works unchanged.
Output: RUNS/k1/cues/ (jobs.json, renders/, scores.jsonl; GeoRanker)
Run: <py3.12> experiments/mpl_eps_expmech/run_cue.py --images <stem> <stem> <stem>
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime  # noqa: E402

runtime.activate("georanker")

import numpy as np  # noqa: E402

import data  # noqa: E402
import scores  # noqa: E402
from run import E1_EXTRA_SEEDS, E1_NEAR, stable_int  # noqa: E402
from scores import release_path  # noqa: E402

OUT = runtime.RUNS / "k1" / "cues"


def build(stems):
    from extract_v2_greedy import cue_list
    from render import V2_DESC, protected_region
    g = data.geometry()
    jobs, _ = scores.load("c1", "selected")
    recs = {r["image_id"]: r for r in data.load_images()}
    plan, regions = [], {}
    for item in jobs["images"]:
        stem = Path(item["image_id"]).stem
        if stem not in stems:
            continue
        L = item["gt_cluster"]
        cues = cue_list(recs[item["image_id"]])
        near = [int(i) for i in np.argsort(g["D_km"][L], kind="stable")[:E1_NEAR]]
        cities = list(range(len(g["clusters"])))
        city_jobs = [(c, 0) for c in cities] + [(c, s) for c in near for s in E1_EXTRA_SEEDS]
        for k in item["cues"]:
            region = protected_region(cues[k]["raw"])
            pid = f"{stem}__cue{k}.jpg"
            regions[pid] = (region, [V2_DESC.get(cues[k]["category"], "commercial")])
            plan.append(dict(image_id=pid, source_image_id=item["image_id"], gt_label=item["gt_label"], gt_cluster=L,
                             cue_index=k, cue_name=cues[k]["name"], cue_category=cues[k]["category"],
                             mask_frac=float(region.mean()), cities=cities, seeds=[0],
                             jobs=[["original", 0], ["erase", 0], ["erase", 1]] + [list(j) for j in city_jobs]))
    return plan, regions, recs


def render_phase(plan, regions, recs):
    import torch
    from render import Renderer, prompt_mixed
    clusters = data.geometry()["clusters"]
    renderer = None
    for item in plan:
        todo = [(t, s) for t, s in item["jobs"] if t != "original" and not release_path(OUT, item["image_id"], t, s).exists()]
        if not todo:
            continue
        renderer = renderer or Renderer()
        img = data.load_image(recs[item["source_image_id"]])
        region, keys = regions[item["image_id"]]
        release_path(OUT, item["image_id"], 0, 0).parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        for target, seed in todo:
            city = None if target == "erase" else clusters[target]
            rel = renderer.render(img, region, None, city, stable_int(item["image_id"], "k1", target, seed),
                                  prompt=prompt_mixed(keys, city))
            p = release_path(OUT, item["image_id"], target, seed)
            tmp = p.with_suffix(".tmp.png")
            rel.save(tmp)
            tmp.replace(p)
        print(f"render {item['gt_label'][:20]} / {item['cue_name'][:24]}: {len(todo)} in {time.time() - t0:.0f}s "
              f"(region {item['mask_frac']:.3f}, {keys})", flush=True)
    if renderer is not None:
        del renderer
        torch.cuda.empty_cache()


def score_phase(plan, recs):
    from PIL import Image
    from georanker_fast import score_gallery
    gallery = data.load_gallery()
    path = OUT / "scores.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(l)["key"] for l in path.read_text(encoding="utf-8").splitlines()}
    with path.open("a", encoding="utf-8") as fh:
        for item in plan:
            todo = [(t, s) for t, s in item["jobs"] if f"{item['image_id']}|{t}|{s}" not in done]
            if not todo:
                continue
            t0 = time.time()
            for target, seed in todo:
                if target == "original":
                    rel = data.load_image(recs[item["source_image_id"]])
                else:
                    p = release_path(OUT, item["image_id"], target, seed)
                    if not p.exists():
                        continue
                    rel = Image.open(p).convert("RGB")
                fh.write(json.dumps(dict(key=f"{item['image_id']}|{target}|{seed}", image_id=item["image_id"],
                                         target=target, seed=seed, rewards=score_gallery(rel, gallery))) + "\n")
                fh.flush()
            print(f"score {item['gt_label'][:20]} / {item['cue_name'][:24]}: {len(todo)} in {time.time() - t0:.0f}s",
                  flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True, help="stems of experiment-C images")
    ap.add_argument("--phase", choices=["render", "score", "all"], default="all")
    args = ap.parse_args()
    (OUT / "renders").mkdir(parents=True, exist_ok=True)
    plan, regions, recs = build(set(args.images))
    jp = OUT / "jobs.json"
    old = json.loads(jp.read_text(encoding="utf-8"))["images"] if jp.exists() else []
    keep = [o for o in old if o["image_id"] not in {p["image_id"] for p in plan}]
    jp.write_text(json.dumps(dict(stage="k1", category="cues", images=keep + plan), ensure_ascii=False, indent=1),
                  encoding="utf-8")
    if args.phase in ("render", "all"):
        render_phase(plan, regions, recs)
    if args.phase in ("score", "all"):
        score_phase(plan, recs)
    print("done", OUT, flush=True)


if __name__ == "__main__":
    main()
