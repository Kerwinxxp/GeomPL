"""V1: iterative residual-clue mining (idea from DoxBench, Luo et al. ICLR 2026: extract the clues the
attacker itself reasons with, via a chain-of-thought clue list).

For each unique E1 pilot image:
  state 0  mask M0 = union of all existing maskable cues (dilated), as in diag_residual "gray_all"
  round k  the image with M_{k-1} grayed goes to GPT-4o with a CoT clue-listing prompt; it returns
           its clues (each tagged local = can be outlined, or global = property of the whole image),
           a segmentation phrase per local clue, and a location estimate (lat, lon).
           Local clues are segmented by SAM3 on the ORIGINAL image; ALL instances are kept (including
           ones whose box exceeds 40% of the frame, which the original extraction dropped as
           degenerate); M_k = M_{k-1} U new (dilated).
  stop     after round K_MAX, or when a round yields no new local clue / no new pixels.
GPT-4o also gives an estimate on the original image and on the final state (no grounding).
Scoring of every state by GeoRanker and StreetCLIP is separate (--step score_*), then --step analyse.

Output: RUNS/v1_mining/<stem>/state{k}.png, mask{k}.png, gpt_round{k}.json;
        results/v1_mining.{json,md}
Run (cue_extract env for mining):
  <py3.12> experiments/mpl_eps_expmech/v1_mining.py --step mine
  <py3.12> experiments/mpl_eps_expmech/v1_mining.py --step score_georanker
  <py3.12> experiments/mpl_eps_expmech/v1_mining.py --step score_streetclip
  python   experiments/mpl_eps_expmech/v1_mining.py --step analyse
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import runtime  # noqa: E402

OUT = runtime.RUNS / "v1_mining"
RESULTS = HERE / "results"
K_MAX = 3
LARGE = 0.40

PROMPT = """You are an expert in image geolocation. Some areas of this photo may have been removed and
filled with flat gray; ignore the gray areas and use only what is still visible.

Step 1. Extract the clues you can use for predicting where the photo was taken, with a short analysis
of each. List every clue that carries location information, including subtle ones (vegetation,
terrain, sky and light, road surface and markings, poles and wires, building materials, vehicles,
clothing, colours, style of the scene).
For each clue say whether it is
  "local":  a visible thing or area that could be outlined with a mask, or
  "global": a property of the whole image that cannot be outlined (overall lighting, weather,
            general impression of the style).
For each local clue give "segment_query": a short noun phrase (1-4 words) naming the visible thing,
e.g. "palm trees", "asphalt road", "red tile roofs", "street lamp".

Step 2. Give your best estimate of the location.

Reply with ONLY this JSON:
{{"clues": [{{"name": "...", "analysis": "...", "scope": "local" or "global", "segment_query": "..."}}],
  "location": {{"place": "city, country", "lat": number, "lon": number, "confidence": number between 0 and 1}}}}"""


def pilot_images():
    seen, out = set(), []
    for d in sorted((runtime.RUNS / "diag_residual" / "images").iterdir()):
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        if meta["image_id"] not in seen:
            seen.add(meta["image_id"])
            out.append(meta)
    return out


def haversine(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(min(1.0, h)))


def mine():
    import numpy as np
    from PIL import Image
    import data
    from cue_extract.mllm import MLLMClient
    from cue_extract.sam3_seg import segment_with_fallback
    from diag_residual import all_cue_mask
    from render import GRAY, protected_region

    client = MLLMClient(model="gpt-4o", cache_dir=str(runtime.RUNS / ".mllm_cache"), temperature=0.0)
    images = {r["image_id"]: r for r in data.load_images()}
    for meta in pilot_images():
        rec = images[meta["image_id"]]
        d = OUT / Path(meta["image_id"]).stem
        d.mkdir(parents=True, exist_ok=True)
        (d / "meta.json").write_text(json.dumps(dict(meta, gt_gps=[rec["lat"], rec["lon"]])), encoding="utf-8")
        img = data.load_image(rec)
        arr = np.asarray(img)
        if not (d / "gpt_original.json").exists():
            (d / "gpt_original.json").write_text(json.dumps(client.vision_json(PROMPT, img), ensure_ascii=False,
                                                            indent=1), encoding="utf-8")
        mask = protected_region(all_cue_mask(rec))
        for k in range(0, K_MAX + 1):
            state = arr.copy()
            state[mask] = GRAY
            Image.fromarray(state).save(d / f"state{k}.png")
            Image.fromarray((mask * 255).astype(np.uint8)).save(d / f"mask{k}.png")
            gp = d / f"gpt_round{k + 1}.json"
            if gp.exists():
                reply = json.loads(gp.read_text(encoding="utf-8"))
            else:
                reply = client.vision_json(PROMPT, Image.fromarray(state))
            if k == K_MAX:                          # final state: estimate only, no more grounding
                gp.write_text(json.dumps(reply, ensure_ascii=False, indent=1), encoding="utf-8")
                break
            grounded, new = [], np.zeros_like(mask)
            for c in reply.get("clues", []):
                if c.get("scope") != "local" or not c.get("segment_query"):
                    continue
                inst, used = segment_with_fallback(img, c["segment_query"], c.get("name", ""))
                area = [float(i["mask"].mean()) for i in inst]
                box = [(i["bbox"][2] - i["bbox"][0]) * (i["bbox"][3] - i["bbox"][1]) / (img.width * img.height)
                       for i in inst]
                for i in inst:
                    new |= i["mask"]
                grounded.append(dict(name=c.get("name"), query=c["segment_query"], used_query=used,
                                     n_instances=len(inst), areas=area, n_large=int(sum(b > LARGE for b in box))))
            reply["grounding"] = grounded
            gp.write_text(json.dumps(reply, ensure_ascii=False, indent=1), encoding="utf-8")
            grown = protected_region(new) & ~mask
            print(f"{meta['gt_label'][:24]:25s} round {k + 1}: {len(grounded)} local clues, "
                  f"+{grown.mean():.3f} area -> {(mask | grown).mean():.3f}", flush=True)
            if not grown.any():
                # nothing new: keep the same state for the remaining rounds (record estimate once more)
                (d / "stopped_after.txt").write_text(str(k + 1))
                for j in range(k + 1, K_MAX + 1):
                    Image.fromarray(state).save(d / f"state{j}.png")
                    Image.fromarray((mask * 255).astype(np.uint8)).save(d / f"mask{j}.png")
                    (d / f"gpt_round{j + 1}.json").write_text(json.dumps(reply, ensure_ascii=False, indent=1),
                                                             encoding="utf-8")
                break
            mask = mask | grown


def score(attacker):
    from PIL import Image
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
        for d in sorted(p for p in OUT.iterdir() if p.is_dir()):
            for k in range(K_MAX + 1):
                key = f"{d.name}|state{k}"
                if key in done or not (d / f"state{k}.png").exists():
                    continue
                fh.write(json.dumps(dict(key=key, rewards=fn(Image.open(d / f"state{k}.png").convert("RGB")))) + "\n")
                fh.flush()


def analyse():
    import numpy as np
    sys.path.insert(0, str(runtime.ROOT))
    import data
    from PIL import Image
    g = data.geometry()
    D = g["D_km"]
    blank = {}
    for att in ("georanker", "streetclip"):
        for l in (runtime.RUNS / "diag_residual" / f"scores_{att}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            name, v = r["key"].split("|")
            if v in ("blank", "original"):
                blank[(att, name.split("__")[0], v)] = data.merge_logprobs(data.rewards_to_logprobs(r["rewards"]))
    sc = {}
    for att in ("georanker", "streetclip"):
        p = OUT / f"scores_{att}.jsonl"
        if p.exists():
            for l in p.read_text(encoding="utf-8").splitlines():
                r = json.loads(l)
                sc[(att, r["key"])] = data.merge_logprobs(data.rewards_to_logprobs(r["rewards"]))
    per = []
    for d in sorted(p for p in OUT.iterdir() if p.is_dir()):
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        L, stem = meta["gt_cluster"], d.name
        row = dict(image=meta["gt_label"], image_id=meta["image_id"], states=[])
        gpts = [json.loads((d / "gpt_original.json").read_text(encoding="utf-8"))] + \
               [json.loads((d / f"gpt_round{k + 1}.json").read_text(encoding="utf-8")) for k in range(K_MAX + 1)]
        for k in range(-1, K_MAX + 1):                # -1 = original image
            st = dict(state=k)
            if k >= 0:
                st["coverage"] = float((np.asarray(Image.open(d / f"mask{k}.png")) > 127).mean())
            gj = gpts[k + 1]
            loc = gj.get("location") or {}
            try:
                st["gpt4o_km"] = haversine((float(loc["lat"]), float(loc["lon"])), meta["gt_gps"])
            except (KeyError, TypeError, ValueError):
                st["gpt4o_km"] = None
            st["n_global"] = sum(c.get("scope") == "global" for c in gj.get("clues", []))
            st["n_local"] = sum(c.get("scope") == "local" for c in gj.get("clues", []))
            st["global_clues"] = [c.get("name") for c in gj.get("clues", []) if c.get("scope") == "global"]
            for att in ("georanker", "streetclip"):
                b = blank.get((att, stem, "blank"))
                lp = blank.get((att, stem, "original")) if k == -1 else sc.get((att, f"{stem}|state{k}"))
                if lp is None or b is None:
                    continue
                st[att] = dict(evidence=float(lp[L] - b[L]), rank=int((lp > lp[L]).sum()) + 1,
                               top1_km=float(D[L, int(np.argmax(lp))]))
            row["states"].append(st)
        per.append(row)
    names = ["original", "existing cues removed"] + [f"+ mining round {k}" for k in range(1, K_MAX + 1)]
    lines = ["# V1 residual-clue mining (E1 pilot images)", "",
             f"{len(per)} unique images. Evidence = log p(true) - log p_blank(true) in nats; hit = top-1 (or GPT-4o "
             "estimate) within 200 km. Medians over images.", "",
             "| state | mask coverage | GeoRanker evidence | GeoRanker hit | StreetCLIP evidence | StreetCLIP hit | "
             "GPT-4o error (km) | GPT-4o hit | GPT-4o local / global clues |", "|---|---|---|---|---|---|---|---|---|"]
    for i, nm in enumerate(names):
        sts = [r["states"][i] for r in per]
        cov = np.median([s.get("coverage", 0.0) for s in sts])
        cells = []
        for att in ("georanker", "streetclip"):
            v = [s[att] for s in sts if att in s]
            cells += [f"{np.median([x['evidence'] for x in v]):+.2f}" if v else "-",
                      f"{np.mean([x['top1_km'] < 200 for x in v]):.0%}" if v else "-"]
        km = [s["gpt4o_km"] for s in sts if s["gpt4o_km"] is not None]
        lines.append(f"| {nm} | {cov:.2f} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | "
                     f"{np.median(km):.0f} | {np.mean(np.array(km) < 200):.0%} | "
                     f"{np.median([s['n_local'] for s in sts]):.0f} / {np.median([s['n_global'] for s in sts]):.0f} |")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "v1_mining.json").write_text(json.dumps(per, indent=1, ensure_ascii=False), encoding="utf-8")
    (RESULTS / "v1_mining.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["mine", "score_georanker", "score_streetclip", "analyse"], required=True)
    args = ap.parse_args()
    if args.step == "analyse":
        analyse()
        return
    runtime.activate("georanker" if args.step == "score_georanker" else "streetclip")
    if args.step == "mine":
        mine()
    else:
        score(args.step.split("_")[1])


if __name__ == "__main__":
    main()
