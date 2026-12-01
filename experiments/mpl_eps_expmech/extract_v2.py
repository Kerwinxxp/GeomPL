"""Cue extraction v2: scene-substrate checklist + no large-mask drop + residual mining.

Why: V1 (v1_mining.py) showed the original extraction (cue_extract/) captures only ~43% of
GeoRanker's evidence; the rest sits in large, low-salience scene regions (vegetation, terrain,
road surface, ordinary buildings, sky) that were never listed or were dropped by the 40%-box rule.

Per image (in the SAM3 (W, H) frame):
  round 0   GPT-4o, chain-of-thought clue list (DoxBench-style) with a substrate checklist, on the
            original image. Each clue: name, analysis, category (CATEGORIES), scope local/global,
            segment_query. Local clues are segmented by SAM3 (with query fallbacks); instances
            covering >= 95% of the frame are dropped as grounding failures, all others kept.
  round 1-2 the image with the dilated union of all masks so far filled gray goes back to GPT-4o
            ("list only clues still visible"); new local clues are segmented and added.
            Stops early when a round adds no pixels.
Output: RUNS/extract_v2/cues/<stem>.json (clues with RLE masks, global clues, GPT-4o estimates)

Validation (--step score_* / analyse): gray the dilated union of (a) the original extraction's
maskable cues and (b) all v2 local cues, score with GeoRanker and StreetCLIP, and report the share
of the original image's true-city evidence (vs an all-gray image) that survives.

Run (cue_extract env for extraction):
  <py3.12> experiments/mpl_eps_expmech/extract_v2.py --step extract --set pilot|all
  <py3.12> experiments/mpl_eps_expmech/extract_v2.py --step score_georanker --set pilot|all
  <py3.12> experiments/mpl_eps_expmech/extract_v2.py --step score_streetclip --set pilot|all
  python   experiments/mpl_eps_expmech/extract_v2.py --step analyse --set pilot|all
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import runtime  # noqa: E402

OUT = runtime.RUNS / "extract_v2"
RESULTS = HERE / "results"
ROUNDS = 3                      # round 0 + 2 residual rounds
MAX_FRAC = 0.95
CATEGORIES = ["landmarks/buildings", "architecture", "text/signage", "road/infrastructure",
              "vehicles/license plates", "commercial/cultural", "people/clothing", "vegetation",
              "terrain/water", "sky/weather", "other"]

PROMPT = """You are an expert in image geolocation.{residual}

Step 1. Extract ALL clues you can use to predict where this photo was taken, with a short analysis of
each. Besides salient clues (text, signs, landmarks, distinctive buildings), go through this checklist
and include EVERY visible item that carries any location information, however ordinary:
  - vegetation: trees, palms, shrubs, grass, crops, dry or green ground cover
  - terrain and water: mountains, hills, rock, soil colour, beach, sea, lake, river, snow
  - sky and weather: sky, clouds, haze
  - road and infrastructure: road surface, lane markings, kerbs, sidewalks, paving, poles, overhead
    wires, street lamps, railway, bridges, fences, traffic signs (the physical sign)
  - buildings: ordinary buildings, roofs, walls, windows, balconies, building materials, fences
  - vehicles and licence plates
  - people: clothing, uniforms, accessories
  - commercial and cultural: shops, stalls, goods, advertisements, flags, decorations
  - text and signage: any readable or partly readable text
For each clue give:
  "category": one of {categories}
  "scope": "local" if it is a visible thing or area that can be outlined with a mask (this includes
           large areas such as the sky, a road, a hillside or all trees); "global" only for properties
           of the whole image that cannot be outlined (overall lighting, sun angle, general impression)
  "segment_query": for local clues, a short noun phrase (1-4 words) naming the visible thing
                   ("palm trees", "asphalt road", "sky", "red tile roofs", "overhead wires")

Step 2. Give your best estimate of the location.

Reply with ONLY this JSON:
{{"clues": [{{"name": "...", "analysis": "...", "category": "...", "scope": "local" or "global",
             "segment_query": "..."}}],
  "location": {{"place": "city, country", "lat": number, "lon": number, "confidence": number}}}}"""
RESIDUAL = ("\nSome areas of this photo have been removed and filled with flat gray. Ignore the gray "
            "areas and list only clues that are still visible.")


def image_set(which):
    import data
    recs = data.load_images()
    if which == "all":
        return [r for r in recs if data.frame_size(r)]
    pilot = {p.name for p in (runtime.RUNS / "v1_mining").iterdir() if p.is_dir()}
    return [r for r in recs if Path(r["image_id"]).stem in pilot]


def haversine(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(min(1.0, h)))


def local_union(rec_json, shape):
    """Union of every kept local instance mask in a v2 record."""
    import numpy as np
    from cue_extract.rle import rle_to_mask
    u = np.zeros(shape, bool)
    for c in rec_json["clues"]:
        for inst in c.get("instances", []):
            u |= rle_to_mask(inst["mask_rle"])
    return u


def extract(which):
    import numpy as np
    from PIL import Image
    import data
    from cue_extract.mllm import MLLMClient
    from cue_extract.rle import mask_to_rle
    from cue_extract.sam3_seg import segment_with_fallback
    from render import GRAY, protected_region

    client = MLLMClient(model="gpt-4o", cache_dir=str(runtime.RUNS / ".mllm_cache"), temperature=0.0)
    (OUT / "cues").mkdir(parents=True, exist_ok=True)
    for rec in image_set(which):
        path = OUT / "cues" / (Path(rec["image_id"]).stem + ".json")
        if path.exists():
            continue
        img = data.load_image(rec)
        arr = np.asarray(img)
        H, W = arr.shape[:2]
        out = dict(image_id=rec["image_id"], gt_label=rec["gt_label"], gt_gps=[rec["lat"], rec["lon"]],
                   image_size=[W, H], clues=[], global_clues=[], estimates=[], rounds_run=0)
        union = np.zeros((H, W), bool)
        for r in range(ROUNDS):
            state = arr.copy()
            if r:
                state[protected_region(union)] = GRAY
            prompt = PROMPT.format(residual=RESIDUAL if r else "", categories=", ".join(CATEGORIES))
            reply = client.vision_json(prompt, Image.fromarray(state))
            loc = reply.get("location") or {}
            try:
                km = haversine((float(loc["lat"]), float(loc["lon"])), out["gt_gps"])
            except (KeyError, TypeError, ValueError):
                km = None
            out["estimates"].append(dict(round=r, place=loc.get("place"), error_km=km))
            before = union.copy()
            for c in reply.get("clues", []):
                cat = c.get("category") if c.get("category") in CATEGORIES else "other"
                if c.get("scope") != "local" or not c.get("segment_query"):
                    out["global_clues"].append(dict(round=r, name=c.get("name"), category=cat,
                                                    analysis=c.get("analysis")))
                    continue
                inst, used = segment_with_fallback(img, c["segment_query"], c.get("name", ""))
                kept = []
                for i in inst:
                    frac = float(i["mask"].mean())
                    if frac >= MAX_FRAC:
                        continue
                    union |= i["mask"]
                    kept.append(dict(mask_rle=mask_to_rle(i["mask"]), score=i["score"], bbox=i["bbox"],
                                     area=frac))
                out["clues"].append(dict(round=r, name=c.get("name"), analysis=c.get("analysis"), category=cat,
                                         segment_query=c["segment_query"], used_query=used, instances=kept))
            out["rounds_run"] = r + 1
            grown = (union & ~before).mean()
            print(f"{rec['gt_label'][:24]:25s} round {r}: coverage {union.mean():.3f} (+{grown:.3f}), "
                  f"estimate {km if km is None else round(km)} km", flush=True)
            if r and grown == 0:
                break
        out["coverage"] = float(union.mean())
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)


def states_for(rec):
    """-> {name: PIL image} for scoring: original, old extraction grayed, v2 grayed, blank."""
    import numpy as np
    from PIL import Image
    import data
    from diag_residual import all_cue_mask
    from render import GRAY, protected_region
    img = data.load_image(rec)
    arr = np.asarray(img)
    v2 = json.loads((OUT / "cues" / (Path(rec["image_id"]).stem + ".json")).read_text(encoding="utf-8"))
    out = {"original": img, "blank": Image.fromarray(np.full_like(arr, GRAY))}
    for name, m in (("old_removed", all_cue_mask(rec)), ("v2_removed", local_union(v2, arr.shape[:2]))):
        a = arr.copy()
        a[protected_region(m)] = GRAY
        out[name] = Image.fromarray(a)
    return out


def score(which, attacker):
    import data
    gallery = data.load_gallery()
    if attacker == "georanker":
        from georanker_fast import score_gallery
        fn = lambda im: score_gallery(im, gallery)  # noqa: E731
    else:
        from score_streetclip import StreetClip
        fn = StreetClip([g["label"] for g in gallery]).logits
    path = OUT / f"scores_{attacker}.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(l)["key"] for l in path.read_text(encoding="utf-8").splitlines()}
    with path.open("a", encoding="utf-8") as fh:
        for rec in image_set(which):
            stem = Path(rec["image_id"]).stem
            if not (OUT / "cues" / (stem + ".json")).exists():
                continue
            if all(f"{stem}|{s}" in done for s in ("original", "blank", "old_removed", "v2_removed")):
                continue
            for name, im in states_for(rec).items():
                key = f"{stem}|{name}"
                if key not in done:
                    fh.write(json.dumps(dict(key=key, rewards=fn(im))) + "\n")
                    fh.flush()


def analyse(which):
    import numpy as np
    sys.path.insert(0, str(runtime.ROOT))
    import data
    from collections import Counter
    g = data.geometry()
    D = g["D_km"]
    recs = [r for r in image_set(which) if (OUT / "cues" / (Path(r["image_id"]).stem + ".json")).exists()]
    lines = [f"# Cue extraction v2 validation ({which}: {len(recs)} images)", "",
             "Retained evidence = (log p(true) after graying the cue union - log p_blank(true)) / (same for the "
             "original), per image; medians. Hit = top-1 within 200 km. Coverage = dilated mask share of the frame.",
             "", "| attacker | state | coverage | evidence (nats) | retained share | hit@200km |",
             "|---|---|---|---|---|---|"]
    summary = {}
    for att in ("georanker", "streetclip"):
        p = OUT / f"scores_{att}.jsonl"
        if not p.exists():
            continue
        sc = {}
        for l in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            sc[r["key"]] = data.merge_logprobs(data.rewards_to_logprobs(r["rewards"]))
        rows = []
        for rec in recs:
            stem, L = Path(rec["image_id"]).stem, rec["gt_cluster"]
            if not all(f"{stem}|{s}" in sc for s in ("original", "blank", "old_removed", "v2_removed")):
                continue
            b = sc[f"{stem}|blank"][L]
            ev = {s: float(sc[f"{stem}|{s}"][L] - b) for s in ("original", "old_removed", "v2_removed")}
            hit = {s: bool(D[L, int(np.argmax(sc[f'{stem}|{s}']))] < 200) for s in ev}
            rows.append(dict(image_id=rec["image_id"], evidence=ev, hit=hit))
        summary[att] = rows
        pos = [r for r in rows if r["evidence"]["original"] > 0.5]      # retained share only where there is evidence
        for s in ("original", "old_removed", "v2_removed"):
            cov = "-" if s == "original" else f"{np.median([coverage(r['image_id'], s) for r in rows]):.2f}"
            share = np.median([r["evidence"][s] / r["evidence"]["original"] for r in pos])
            lines.append(f"| {att} | {s} | {cov} | {np.median([r['evidence'][s] for r in rows]):+.2f} | "
                         f"{share:.0%} (n={len(pos)}) | {np.mean([r['hit'][s] for r in rows]):.0%} |")
    cats, scopes, estimates = Counter(), Counter(), []
    for rec in recs:
        v2 = json.loads((OUT / "cues" / (Path(rec["image_id"]).stem + ".json")).read_text(encoding="utf-8"))
        for c in v2["clues"]:
            if c["instances"]:
                cats[c["category"]] += 1
        scopes["global"] += len(v2["global_clues"])
        scopes["local"] += sum(bool(c["instances"]) for c in v2["clues"])
        estimates.append([e["error_km"] for e in v2["estimates"]])
    lines += ["", "Grounded local clues by category: " + ", ".join(f"{k} {v}" for k, v in cats.most_common()),
              f"Local (grounded) / global clues: {scopes['local']} / {scopes['global']}"]
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"extract_v2_{which}.json").write_text(json.dumps(dict(summary=summary, categories=cats),
                                                                 indent=1), encoding="utf-8")
    (RESULTS / f"extract_v2_{which}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


_COV = {}


def coverage(image_id, state):
    """Dilated mask coverage of a scored state (cached)."""
    key = (image_id, state)
    if key not in _COV:
        import numpy as np
        import data
        from diag_residual import all_cue_mask
        from render import protected_region
        rec = next(r for r in data.load_images() if r["image_id"] == image_id)
        if state == "old_removed":
            m = all_cue_mask(rec)
        else:
            v2 = json.loads((OUT / "cues" / (Path(image_id).stem + ".json")).read_text(encoding="utf-8"))
            W, H = v2["image_size"]
            m = local_union(v2, (H, W))
        _COV[key] = float(protected_region(m).mean())
    return _COV[key]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["extract", "score_georanker", "score_streetclip", "analyse"], required=True)
    ap.add_argument("--set", choices=["pilot", "all"], default="pilot")
    args = ap.parse_args()
    if args.step == "analyse":
        analyse(args.set)
        return
    runtime.activate("georanker" if args.step == "score_georanker" else "streetclip")
    if args.step == "extract":
        extract(args.set)
    else:
        score(args.set, args.step.split("_")[1])


if __name__ == "__main__":
    main()
