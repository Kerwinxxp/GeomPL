"""Cue extraction (route B + SAM 3):
  1. GPT-4o grounded location reasoning on the clean image -> self-reported cues
     {name, category, reasoning, confidence}
  2. feed each cue's **semantic name** to SAM 3 as a text prompt -> clean masks (replacing
     VLM-drawn boxes / automatic segmentation)
  3. flag_degenerate + assign_maskable

Writes cue_extract/results_sam3/<id>.json (the schema every downstream script reads) plus
the annotated overlays in figures_sam3/.

Run: cue_extract/.venv/Scripts/python.exe -m cue_extract.run_extract_sam3 [--ids ...]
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

from PIL import Image

from cue_extract.common import load_subsets
from cue_extract.grounded import locate_and_ground
from cue_extract.merge import assign_maskable, flag_degenerate
from cue_extract.mllm import MLLMClient
from cue_extract.rle import mask_to_rle
from cue_extract.sam3_seg import segment_with_fallback
from cue_extract.viz import render

CONFIG = os.path.join(ROOT, "config.yaml")
OUTDIR = os.path.join(os.path.dirname(__file__), "results_sam3")
FIGDIR = os.path.join(os.path.dirname(__file__), "figures_sam3")

PILOT_IDS = [
    "181848051_3f34be1b5d_68_70323761@N00.jpg", "261517384_292417efcc_117_60558526@N00.jpg",
    "311344213_4b003f4ab1_114_63163416@N00.jpg", "370717727_f9564e3587_150_13527886@N00.jpg",
    "847733166_0573338bfb_1321_89904893@N00.jpg",
]


def build_client(config_path=CONFIG, model=None):
    """Build the GPT-4o client from config.yaml. The API key is read only from OPENAI_API_KEY."""
    import yaml
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return MLLMClient(
        model=model or cfg.get("model", "gpt-4o"),
        base_url=cfg.get("base_url"),
        cache_dir=cfg.get("cache_dir", ".mllm_cache"),
        temperature=cfg.get("decode_temperature", 0.0),
        max_pixels=cfg.get("max_pixels", 1280 * 28 * 28),
    )


def extract_one(client, image, seg_thresh=0.3, frontend="grounded", detector_client=None, analyzer_client=None):
    """One image -> {location_guess, geo_privacy_cues, n_unlocalized} (GPT-4o-proposed cues)."""
    if frontend == "geominer":
        from cue_extract.geominer import locate_and_ground as geominer
        res = geominer(client,image,detector_client,analyzer_client)
    elif frontend == "grounded":
        res = locate_and_ground(client, image)
    else:
        raise ValueError(f"Unknown frontend: {frontend}")
    gp, unlocalized = [], 0
    for c in res["cues"]:
        if frontend == "geominer" and not c.get("segment_query"):
            insts, used = [], ""
        else:
            insts, used = segment_with_fallback(
                image, c.get("segment_query", ""), c["cue"], threshold=seg_thresh)
        entry = {"cue": c["cue"], "category": c["category"], "is_text": c["is_text"],
                 "reasoning": c["reasoning"], "confidence": c["confidence"],
                 "segment_query": c.get("segment_query", ""), "used_query": used}
        if "source_ids" in c:
            entry["source_ids"] = c["source_ids"]
        if insts:
            entry["instances"] = [{"bbox": ins["bbox"], "score": round(ins["score"], 3),
                                   "source": "sam3", "mask_rle": mask_to_rle(ins["mask"])}
                                  for ins in insts]
        else:
            entry["instances"] = []; unlocalized += 1   # kept but unlocalised (recorded, never ablated)
        gp.append(entry)
    gp = assign_maskable(flag_degenerate(gp, image.size))   # 3. (no instances -> maskable=False)
    result = {"location_guess": res["location_guess"], "geo_privacy_cues": gp,
              "n_unlocalized": unlocalized}
    if "extraction" in res:
        result["extraction"] = res["extraction"]
    return result


def fig_stems(ids):
    """-> {image_id: figure stem}.

    Historically the stem is the leading `_`-separated token of the Flickr id, which is
    unique for im2gps3k.  Manifests whose ids share that token (e.g. `dox_L2_120.jpg`)
    would collide and overwrite each other's overlay, so fall back to the sanitised full
    id for the whole batch in that case.  im2gps3k runs keep their historical filenames.
    """
    short = [i.split("_")[0] for i in ids]
    if len(set(short)) == len(ids):
        return dict(zip(ids, short))
    return {i: "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in i) for i in ids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default=None,
                    help="comma-separated image_ids; default = the 5 pilot ids, "
                         "or every id in --src when --src is given")
    ap.add_argument("--src", default=None,
                    help="extra subset JSONL manifest (read in addition to data/subset*.jsonl); "
                         "for datasets that must stay out of that glob")
    ap.add_argument("--thresh", type=float, default=0.5)
    ap.add_argument("--frontend", choices=["grounded","geominer"], default="grounded")
    ap.add_argument("--outdir")
    ap.add_argument("--figdir")
    ap.add_argument("--detector-model")
    ap.add_argument("--analyzer-model")
    args = ap.parse_args()
    if args.ids:
        ids = [x for x in args.ids.split(",") if x]
    elif args.src:
        src = args.src if os.path.isabs(args.src) else os.path.join(ROOT, args.src)
        ids = [json.loads(l)["image_id"] for l in open(src, encoding="utf-8") if l.strip()]
    else:
        ids = list(PILOT_IDS)
    outdir = args.outdir or (OUTDIR if args.frontend == "grounded" else os.path.join(ROOT,"cue_extract","results_geominer"))
    figdir = args.figdir or (FIGDIR if args.frontend == "grounded" else os.path.join(ROOT,"cue_extract","figures_geominer"))
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(figdir, exist_ok=True)
    client = build_client()
    detector = build_client(model=args.detector_model) if args.detector_model else client
    analyzer = build_client(model=args.analyzer_model) if args.analyzer_model else client
    subset = load_subsets(extra=args.src)
    stems = fig_stems(ids)

    t0 = time.time()
    for i, iid in enumerate(ids, 1):
        out = os.path.join(outdir, iid + ".json")
        p = subset[iid]["path"]; p = p if os.path.isabs(p) else os.path.join(ROOT, p)
        img = client.prepare(Image.open(p))
        run_settings = dict(frontend=args.frontend, threshold=args.thresh,
                            image_rgb_sha256=hashlib.sha256(img.convert('RGB').tobytes()).hexdigest(),
                            models=[detector.model,analyzer.model,client.model])
        run_settings['temperatures'] = [detector.temperature,analyzer.temperature,client.temperature]
        with open(CONFIG,'rb') as stream:
            run_settings['config_sha256'] = hashlib.sha256(stream.read()).hexdigest()
        if args.frontend == 'geominer':
            from cue_extract.geominer import VERSION, DETECTOR, ANALYZER, ADAPTER, CATEGORIES
            run_settings.update(version=VERSION,prompt_sha256=hashlib.sha256((DETECTOR+ANALYZER+ADAPTER+json.dumps(CATEGORIES)).encode()).hexdigest())
        if os.path.exists(out):
            rec = json.load(open(out, encoding="utf-8"))
            if rec.get("extraction",{}).get("frontend","grounded") != args.frontend:
                raise ValueError("Existing record belongs to another frontend; choose a new --outdir")
            if args.frontend == 'geominer' and rec.get('run_settings') != run_settings:
                raise ValueError('GeoMiner settings/input changed; choose a new --outdir')
            cached = True
        else:
            rec = extract_one(client, img, args.thresh,args.frontend,detector,analyzer)
            rec["image_id"] = iid; rec["image_size"] = list(img.size)
            rec['run_settings'] = run_settings
            with open(out+'.tmp','w',encoding='utf-8') as stream:
                json.dump(rec,stream,ensure_ascii=False)
            os.replace(out+'.tmp',out)
            cached = False
        ng = sum(1 for c in rec["geo_privacy_cues"] if c.get("maskable"))
        cats = sorted({(c.get("category") or "?") for c in rec["geo_privacy_cues"] if c.get("maskable")})
        print(f"[{i}/{len(ids)}] {iid[:24]:24s} {'cached' if cached else 'fresh '} "
              f"cues={len(rec['geo_privacy_cues'])} maskable={ng} "
              f"cats={','.join(cats) if cats else '-'} ({time.time()-t0:.0f}s)", flush=True)
        render(img, rec["geo_privacy_cues"],
               os.path.join(figdir, "cuesSAM3_" + stems[iid] + ".png"),
               title=f"{stems[iid]} — guess: {rec['location_guess'][:26]} — "
                     f"{len(rec['geo_privacy_cues'])} cues (SAM3)")
    print("done", flush=True)


if __name__ == "__main__":
    main()
