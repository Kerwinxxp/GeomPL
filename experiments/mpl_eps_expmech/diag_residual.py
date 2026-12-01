"""Diagnostic: how much location information lies OUTSIDE the protected category?

For the E1 pilot images (first 10 per category), GeoRanker and StreetCLIP score six versions:
  original      the image
  gray_target   target-category region (dilated, as in E1) filled gray
  gray_all      union of ALL maskable cues of every category (dilated) filled gray
  sd_all        the same union re-drawn by SD1.5 with a location-free prompt (seed 0)
  only_target   everything EXCEPT the target region filled gray
  blank         the whole image gray (the attacker's belief with no image content)
Metrics per version: p(true city), rank of the true city, top-1 distance, and evidence
log p(true) - log p_blank(true).
Output: RUNS/diag_residual/ (images, scores), results/diag_residual.{json,md}
Run: <python3.12> experiments/mpl_eps_expmech/diag_residual.py --phase all
     (GeoRanker and SD need the GPU alone: pause the E1 chain first)
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import runtime  # noqa: E402

VERSIONS = ["original", "gray_target", "gray_all", "sd_all", "only_target", "blank"]
OUT = runtime.RUNS / "diag_residual"
RESULTS = HERE / "results"


def pilot_items():
    import scores
    items = []
    for cat in ("environment", "architecture", "commercial/cultural"):
        jobs = json.loads((runtime.RUNS / "e1" / scores.SLUG[cat] / "jobs.json").read_text(encoding="utf-8"))
        items += [dict(it, category=cat) for it in jobs["images"][:10]]
    return items


def all_cue_mask(rec):
    import numpy as np
    from cue_extract.common import cue_masks
    import data
    _, _, masks, (W, H) = cue_masks(str(data.SAM3 / (rec["image_id"] + ".json")))
    u = np.zeros((H, W), bool)          # images without any maskable old cue give an empty mask
    for m in masks:
        u |= m
    return u


def build(phase):
    import numpy as np
    from PIL import Image
    import data
    from render import GRAY, protected_region
    images = {r["image_id"]: r for r in data.load_images()}
    renderer = None
    for it in pilot_items():
        d = OUT / "images" / f"{Path(it['image_id']).stem}__{it['category'].split('/')[0]}"
        d.mkdir(parents=True, exist_ok=True)
        rec = images[it["image_id"]]
        img = data.load_image(rec)
        arr = np.asarray(img).copy()
        target = protected_region(data.category_mask(rec, it["category"])[0])
        allr = protected_region(all_cue_mask(rec))
        versions = {"original": arr}
        v = arr.copy(); v[target] = GRAY; versions["gray_target"] = v
        v = arr.copy(); v[allr] = GRAY; versions["gray_all"] = v
        v = arr.copy(); v[~target] = GRAY; versions["only_target"] = v
        versions["blank"] = np.full_like(arr, GRAY)
        for name, a in versions.items():
            if not (d / f"{name}.png").exists():
                Image.fromarray(a).save(d / f"{name}.png")
        if phase in ("render", "all") and not (d / "sd_all.png").exists():
            renderer = renderer or __import__("render").Renderer()
            renderer.render(img, allr, "all", None, 0).save(d / "sd_all.png")
        (d / "meta.json").write_text(json.dumps(dict(image_id=it["image_id"], category=it["category"],
                                                     gt_cluster=it["gt_cluster"], gt_label=it["gt_label"],
                                                     target_frac=float(target.mean()), all_frac=float(allr.mean()))),
                                     encoding="utf-8")
    if renderer is not None:
        import torch
        del renderer
        torch.cuda.empty_cache()


def score(attacker):
    from PIL import Image
    import data
    gallery = data.load_gallery()
    if attacker == "georanker":
        from georanker_fast import score_gallery
        fn = lambda im: score_gallery(im, gallery)  # noqa: E731
    else:
        from score_streetclip import StreetClip
        sc = StreetClip([g["label"] for g in gallery])
        fn = sc.logits
    path = OUT / f"scores_{attacker}.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(l)["key"] for l in path.read_text(encoding="utf-8").splitlines()}
    with path.open("a", encoding="utf-8") as fh:
        for d in sorted((OUT / "images").iterdir()):
            for v in VERSIONS:
                key = f"{d.name}|{v}"
                if key in done or not (d / f"{v}.png").exists():
                    continue
                fh.write(json.dumps(dict(key=key, rewards=fn(Image.open(d / f"{v}.png").convert("RGB")))) + "\n")


def analyse():
    import numpy as np
    import data
    g = data.geometry()
    D = g["D_km"]
    out, lines = {}, ["# Residual-information diagnostic (E1 pilot images)", "",
                      "Medians over the 10 images of each category; p = belief in the true city (137 merged cities; "
                      "uniform = 0.0073); evidence = log p - log p_blank; hit = top-1 within 200 km.", ""]
    for attacker in ("georanker", "streetclip"):
        path = OUT / f"scores_{attacker}.jsonl"
        if not path.exists():
            continue
        rows = {}
        for l in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            rows[r["key"]] = data.merge_logprobs(data.rewards_to_logprobs(r["rewards"]))
        lines += [f"## {attacker}", "", "| category | version | median p(true) | median evidence (nats) | "
                  "median rank | hit@200km |", "|---|---|---|---|---|---|"]
        per = []
        for d in sorted((OUT / "images").iterdir()):
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            L = meta["gt_cluster"]
            rec = dict(meta)
            for v in VERSIONS:
                lp = rows.get(f"{d.name}|{v}")
                if lp is None:
                    continue
                rec[v] = dict(p=float(np.exp(lp[L])), logp=float(lp[L]), rank=int((lp > lp[L]).sum()) + 1,
                              top1_km=float(D[L, int(np.argmax(lp))]))
            per.append(rec)
        for cat in data.CATEGORIES:
            sub = [r for r in per if r["category"] == cat and all(v in r for v in VERSIONS)]
            for v in VERSIONS:
                p = np.median([r[v]["p"] for r in sub])
                ev = np.median([r[v]["logp"] - r["blank"]["logp"] for r in sub])
                rk = np.median([r[v]["rank"] for r in sub])
                hit = np.mean([r[v]["top1_km"] < 200 for r in sub])
                lines.append(f"| {cat} | {v} | {p:.3f} | {ev:+.2f} | {rk:.0f} | {hit:.0%} |")
        lines.append("")
        out[attacker] = per
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "diag_residual.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    (RESULTS / "diag_residual.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["render", "score_georanker", "score_streetclip", "analyse", "all"],
                    default="all")
    args = ap.parse_args()
    if args.phase == "analyse":
        sys.path.insert(0, str(runtime.ROOT))
        analyse()
        return
    runtime.activate("streetclip" if args.phase == "score_streetclip" else "georanker")
    if args.phase in ("render", "all"):
        build("all")
    if args.phase in ("score_georanker", "all"):
        score("georanker")
    if args.phase == "score_streetclip":
        score("streetclip")


if __name__ == "__main__":
    main()
