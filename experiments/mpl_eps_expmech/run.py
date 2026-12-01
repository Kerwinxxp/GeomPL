"""Render + score jobs for one stage and category (GPU; resumable).

  e0  renderer check: per image the true city, 2 nearest others, 3 mid (500-2000 km) and
      4 far (>2000 km) cities, 2 seeds each; plus 'erase' (location-free prompt, 2 seeds)
      and the original image.
  e1  exact design: every city of C (137), seed 0, and seeds 1-2 for the 10 cities nearest the
      true city (they dominate at large eps); plus 'erase' (2 seeds) and original.

Output (RUNS/<stage>/<category slug>/):
  jobs.json     images, their true city, protected-region fraction, targets and seeds
  scores.jsonl  one row per (image, target, seed): 138 GeoRanker rewards (label order)
                (score_streetclip.py adds scores_streetclip.jsonl for the same releases)
  renders/      PNG of every rendered release (scored from these files; also for visual QA)

Run: <python3.12> experiments/mpl_eps_expmech/run.py --stage e0 --category environment --n 10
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
from scores import SLUG, release_path  # noqa: E402


E1_NEAR, E1_EXTRA_SEEDS = 10, (1, 2)


def stable_int(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def e0_targets(D_km, L, image_id):
    rng = np.random.default_rng(stable_int("e0", image_id))
    d = D_km[L]
    order = [int(i) for i in np.argsort(d, kind="stable") if i != L]
    near = order[:2]
    mid = [i for i in order if 500 <= d[i] < 2000 and i not in near]
    far = [i for i in order if d[i] >= 2000]
    mid = sorted(rng.choice(mid, size=min(3, len(mid)), replace=False).tolist()) if mid else []
    far = sorted(rng.choice(far, size=4 + 3 - len(mid), replace=False).tolist())
    return [L] + near + mid + far


def build_jobs(stage, category, n):
    g = data.geometry()
    images = data.eligible_images(category)[:n]
    out = []
    for rec in images:
        L = rec["gt_cluster"]
        if stage == "e0":
            cities, seeds = e0_targets(g["D_km"], L, rec["image_id"]), [0, 1]
            city_jobs = [(c, s) for c in cities for s in seeds]
        else:
            # every city once; the 10 nearest (they carry the weight at large eps) get 3 seeds
            cities, seeds = list(range(len(g["clusters"]))), [0]
            near = [int(i) for i in np.argsort(g["D_km"][L], kind="stable")[:E1_NEAR]]
            city_jobs = [(c, 0) for c in cities] + [(c, s) for c in near for s in E1_EXTRA_SEEDS]
        jobs = [("original", 0)] + [("erase", s) for s in (0, 1)] + city_jobs
        out.append(dict(image_id=rec["image_id"], gt_label=rec["gt_label"], gt_cluster=L,
                        mask_frac=rec["mask_frac"], cues=rec["cues"], cities=cities, seeds=seeds,
                        jobs=[list(j) for j in jobs]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["e0", "e1"], required=True)
    ap.add_argument("--category", choices=data.CATEGORIES, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--limit-images", type=int, default=None, help="only the first k images of the plan")
    ap.add_argument("--phase", choices=["render", "score", "all"], default="all")
    args = ap.parse_args()

    out = runtime.RUNS / args.stage / SLUG[args.category]
    (out / "renders").mkdir(parents=True, exist_ok=True)
    plan = build_jobs(args.stage, args.category, args.n)
    jobs_path = out / "jobs.json"
    old_n = 0
    if jobs_path.exists():
        old = [p["image_id"] for p in json.loads(jobs_path.read_text(encoding="utf-8"))["images"]]
        new = [p["image_id"] for p in plan]
        k = min(len(old), len(new))
        if old[:k] != new[:k]:
            raise RuntimeError("job plan changed; use a new output directory")
        old_n = len(old)
    if len(plan) >= old_n:          # never shrink the recorded plan (an --n 10 rerun after --n 50)
        jobs_path.write_text(json.dumps(dict(stage=args.stage, category=args.category, images=plan),
                                        ensure_ascii=False, indent=1), encoding="utf-8")

    plan = plan[: args.limit_images] if args.limit_images else plan
    # Two phases so SD1.5 and GeoRanker never share the GPU (sharing spills VRAM and is ~20x slower).
    if args.phase in ("render", "all"):
        render_phase(plan, args.category, out)
    if args.phase in ("score", "all"):
        score_phase(plan, out)
    print("done", out, flush=True)


def render_phase(plan, category, out):
    import torch
    from render import Renderer, protected_region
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
        mask, _ = data.category_mask(rec, category)
        region = protected_region(mask)
        release_path(out, item["image_id"], 0, 0).parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        for target, seed in todo:
            city = None if target == "erase" else clusters[target]
            rel = renderer.render(img, region, category, city, stable_int(item["image_id"], category, target, seed))
            p = release_path(out, item["image_id"], target, seed)
            tmp = p.with_suffix(".tmp.png")
            rel.save(tmp)
            tmp.replace(p)
        print(f"render {item['image_id']}: {len(todo)} in {time.time() - t0:.0f}s (region {region.mean():.3f})",
              flush=True)
    del renderer
    torch.cuda.empty_cache()


def score_phase(plan, out):
    from PIL import Image
    from georanker_fast import score_gallery
    gallery = data.load_gallery()
    images = {r["image_id"]: r for r in data.load_images()}
    score_path = out / "scores.jsonl"
    done = set()
    if score_path.exists():
        done = {json.loads(line)["key"] for line in score_path.read_text(encoding="utf-8").splitlines()}
    with score_path.open("a", encoding="utf-8") as fh:
        for item in plan:
            todo = [(t, s) for t, s in item["jobs"] if f"{item['image_id']}|{t}|{s}" not in done]
            if not todo:
                continue
            t0 = time.time()
            for target, seed in todo:
                if target == "original":
                    rel = data.load_image(images[item["image_id"]])
                else:
                    p = release_path(out, item["image_id"], target, seed)
                    if not p.exists():
                        continue
                    rel = Image.open(p).convert("RGB")
                rewards = score_gallery(rel, gallery)
                fh.write(json.dumps(dict(key=f"{item['image_id']}|{target}|{seed}", image_id=item["image_id"],
                                         target=target, seed=seed, rewards=rewards)) + "\n")
                fh.flush()
            print(f"score {item['image_id']}: {len(todo)} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
