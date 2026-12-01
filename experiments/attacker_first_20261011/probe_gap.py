"""Step 1d: which words of the same public lists, left out of the first draft, would name what is now "other"?

Runs SAM 3 with CANDIDATES on the 48 photos and reports, per word, how much of the current "other"
(partition.py) its masks cover.  SAM 3 only; no attacker result is used.

  cue_extract/.venv/Scripts/python.exe probe_gap.py run      (GPU)
  python probe_gap.py                                        (report)
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from segment import MAX_INSTANCES, RUNS, THRESH, original, photos  # noqa: E402

# word: sources (A ADE20K, O COCO-Stuff, P Places365)
CANDIDATES = {
    "plant": "AO", "leaves": "O", "branch": "O", "forest": "P", "dirt": "AO", "gravel": "O", "mud": "O", "sea": "AO",
    "river": "AO", "beach": "P", "pavement": "O", "platform": "O", "stone": "O", "playground": "P", "crowd": "P",
    "cabinet": "AO", "shelf": "AO", "curtain": "AO", "sofa": "AO", "bed": "AO", "desk": "AO", "rug": "AO", "mirror": "AO",
    "book": "AO", "television": "AO", "bottle": "AO", "plate": "A", "cup": "O", "pillow": "AO", "counter": "AO",
    "toy": "AO", "box": "A", "blanket": "AO", "vase": "AO", "basket": "A", "stage": "A", "screen": "A", "hair": "O",
}


def run():
    from cue_extract.sam3_seg import segment_phrase
    (RUNS / "masks_gap").mkdir(exist_ok=True)
    for p in photos():
        out = RUNS / "masks_gap" / f"{p['key']}.npz"
        if out.exists():
            continue
        img = Image.open(original(p["key"])).convert("RGB")
        res = {}
        for w in CANDIDATES:
            hits = segment_phrase(img, w, threshold=THRESH, max_instances=MAX_INSTANCES)
            if hits:
                res[w] = np.packbits(np.any([h["mask"] for h in hits], 0))
                res[w + "|score"] = np.mean([h["score"] for h in hits])
        np.savez_compressed(out, shape=np.array([img.height, img.width]), **res)
        print(p["key"], len(res) // 2, flush=True)


def report():
    from partition import load_partition
    rows = {w: dict(photos=0, gain=[], score=[]) for w in CANDIDATES}
    best = []
    for p in photos():
        d = np.load(RUNS / "masks_gap" / f"{p['key']}.npz")
        h, w_ = d["shape"]
        other = load_partition(p["key"])[0] == 0
        got = np.zeros_like(other)
        for w in CANDIDATES:
            if w in d:
                m = np.unpackbits(d[w])[:h * w_].reshape(h, w_).astype(bool)
                rows[w]["photos"] += 1
                rows[w]["gain"].append(float((m & other).mean()))
                rows[w]["score"].append(float(d[w + "|score"]))
                got |= m & other
        best.append((other.mean(), got.mean()))
    best = np.array(best)
    print(f"'other' now: mean {100 * best[:, 0].mean():.0f}%, median {100 * np.median(best[:, 0]):.0f}%; "
          f"with all candidates: mean {100 * (best[:, 0] - best[:, 1]).mean():.0f}%, "
          f"median {100 * np.median(best[:, 0] - best[:, 1]):.0f}%, max {100 * (best[:, 0] - best[:, 1]).max():.0f}%")
    print("word | sources | photos hit | photos where it names >= 1% of the frame out of 'other' | total 'other' named (sum over photos, % of a frame)")
    for w, r in sorted(rows.items(), key=lambda kv: -sum(kv[1]["gain"])):
        print(f"{w:11s} {CANDIDATES[w]:3s} {r['photos']:3d} {sum(g >= 0.01 for g in r['gain']):3d} {100 * sum(r['gain']):6.0f}"
              + (f"   score {np.mean(r['score']):.2f}" if r["score"] else ""))


if __name__ == "__main__":
    run() if sys.argv[1:] == ["run"] else report()
