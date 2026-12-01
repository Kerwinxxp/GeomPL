"""Attacker-optimal cue order: greedy removal of v2 cues by evidence drop per masked area (GeoRanker).

For each image, starting from the original, every remaining v2 cue is tried: gray the dilated union
of (removed cues + candidate), score with GeoRanker, and pick the cue with the largest
(evidence drop) / (added masked area). Repeat until all cues are removed. This is an oracle order
for GeoRanker (it uses the attacker's own scores), i.e. an upper bound on how much evidence a
cue-level mask of a given size can remove. StreetCLIP then scores the same sequence (transfer).

Output: RUNS/extract_v2/greedy/<stem>.json  (sequence of {cue, name, category, coverage,
        evidence_georanker, evidence_streetclip})
Run:  <py3.12> experiments/mpl_eps_expmech/extract_v2_greedy.py --step greedy --set pilot
      <py3.12> experiments/mpl_eps_expmech/extract_v2_greedy.py --step transfer --set pilot
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import runtime  # noqa: E402

OUT = runtime.RUNS / "extract_v2"
GREEDY = OUT / "greedy"
MIN_AREA = 0.005


def cue_list(rec):
    """-> list of dict(name, category, mask) for v2 cues that have a mask (dilated per cue)."""
    import numpy as np
    from cue_extract.rle import rle_to_mask
    v2 = json.loads((OUT / "cues" / (Path(rec["image_id"]).stem + ".json")).read_text(encoding="utf-8"))
    W, H = v2["image_size"]
    out = []
    for c in sorted(v2["clues"], key=lambda c: c["round"]):
        if not c["instances"]:
            continue
        m = np.zeros((H, W), bool)
        for i in c["instances"]:
            m |= rle_to_mask(i["mask_rle"])
        out.append(dict(name=c["name"], category=c["category"], raw=m))
    return out


def base_evidence(stem, L, attacker):
    import data
    sc = {}
    for l in (OUT / f"scores_{attacker}.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(l)
        if r["key"].startswith(stem + "|"):
            sc[r["key"].split("|")[1]] = data.merge_logprobs(data.rewards_to_logprobs(r["rewards"]))
    return float(sc["original"][L] - sc["blank"][L]), float(sc["blank"][L])


def greedy(which):
    import numpy as np
    from PIL import Image
    import data
    from extract_v2_curve import image_set
    from georanker_fast import score_gallery
    from render import GRAY, protected_region
    gallery = data.load_gallery()
    GREEDY.mkdir(parents=True, exist_ok=True)
    for rec in image_set(which):
        stem, L = Path(rec["image_id"]).stem, rec["gt_cluster"]
        path = GREEDY / f"{stem}.json"
        if path.exists():
            continue
        arr = np.asarray(data.load_image(rec))
        cues = cue_list(rec)
        e0, blank = base_evidence(stem, L, "georanker")
        cache = {}

        def evaluate(ids):
            key = tuple(sorted(ids))
            if key not in cache:
                m = np.zeros(arr.shape[:2], bool)
                for i in key:
                    m |= cues[i]["raw"]
                prot = protected_region(m)
                a = arr.copy()
                a[prot] = GRAY
                lp = data.merge_logprobs(data.rewards_to_logprobs(score_gallery(Image.fromarray(a), gallery)))
                cache[key] = (float(prot.mean()), float(lp[L] - blank))
            return cache[key]

        removed, seq, cov, ev = [], [], 0.0, e0
        remaining = list(range(len(cues)))
        while remaining:
            best = None
            for c in remaining:
                c_cov, c_ev = evaluate(removed + [c])
                gain = (ev - c_ev) / max(c_cov - cov, MIN_AREA)
                if best is None or gain > best[0]:
                    best = (gain, c, c_cov, c_ev)
            _, c, cov, ev = best
            removed.append(c)
            remaining.remove(c)
            seq.append(dict(cue=c, name=cues[c]["name"], category=cues[c]["category"], coverage=cov,
                            evidence_georanker=ev))
        path.write_text(json.dumps(dict(image_id=rec["image_id"], gt_label=rec["gt_label"], evidence0=e0,
                                        n_scored=len(cache), sequence=seq), ensure_ascii=False, indent=1),
                        encoding="utf-8")
        print(f"{rec['gt_label'][:24]:25s} {len(cues)} cues, {len(cache)} scorings; "
              f"first 3: {[s['name'] for s in seq[:3]]}", flush=True)


def transfer(which):
    import numpy as np
    from PIL import Image
    import data
    from extract_v2_curve import image_set
    from render import GRAY, protected_region
    from score_streetclip import StreetClip
    gallery = data.load_gallery()
    sc = StreetClip([g["label"] for g in gallery])
    for rec in image_set(which):
        stem, L = Path(rec["image_id"]).stem, rec["gt_cluster"]
        path = GREEDY / f"{stem}.json"
        if not path.exists():
            continue
        res = json.loads(path.read_text(encoding="utf-8"))
        if all("evidence_streetclip" in s for s in res["sequence"]):
            continue
        arr = np.asarray(data.load_image(rec))
        cues = cue_list(rec)
        e0, blank = base_evidence(stem, L, "streetclip")
        res["evidence0_streetclip"] = e0
        m = np.zeros(arr.shape[:2], bool)
        for s in res["sequence"]:
            m |= cues[s["cue"]]["raw"]
            a = arr.copy()
            a[protected_region(m)] = GRAY
            lp = data.merge_logprobs(data.rewards_to_logprobs(sc.logits(Image.fromarray(a))))
            s["evidence_streetclip"] = float(lp[L] - blank)
        path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["greedy", "transfer"], required=True)
    ap.add_argument("--set", choices=["pilot", "all"], default="pilot")
    args = ap.parse_args()
    runtime.activate("georanker" if args.step == "greedy" else "streetclip")
    greedy(args.set) if args.step == "greedy" else transfer(args.set)


if __name__ == "__main__":
    main()
