"""Step 1a: run SAM 3 with every word of vocab.py on every photo.  No attacker, no LLM.

Photos = the list of photos.py (the 48 of the cue-scale experiment + the extension), at the resolution the
attacker is measured on (RUNS/originals/<key>.png).
Writes RUNS/masks_raw/<key>.npz: masks (packed bits, n x H x W), names, scores, words (the words run).

  cue_extract/.venv/Scripts/python.exe segment.py [key ...]
"""
import os
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
ROOT = HERE.parent
SRC = Path(os.environ.get("GEOBAYES_RUNS", "D:/GeoBayes_runs")) / "cue_scale_pilot_20261005"
RUNS = Path(os.environ.get("GEOBAYES_RUNS", "D:/GeoBayes_runs")) / "attacker_first_20261011"
THRESH, MAX_INSTANCES = 0.5, 50   # threshold as in the existing SAM 3 extraction


def photos():
    """The experiment's photos (photos.py): dicts with key, image_id, path, size, gps, batch."""
    return json.loads((RUNS / "plan.json").read_text(encoding="utf-8"))


def original(key):
    return RUNS / "originals" / f"{key}.png"


def load_raw(key):
    d = np.load(RUNS / "masks_raw" / f"{key}.npz")
    h, w = d["shape"]
    masks = np.unpackbits(d["masks"], axis=1)[:, :h * w].reshape(-1, h, w).astype(bool)
    return masks, d["names"], d["scores"]


def main(keys):
    from sam3_seg import segment_phrase
    from vocab import WORDS
    plan = photos()
    keys = keys or [p["key"] for p in plan]
    (RUNS / "masks_raw").mkdir(parents=True, exist_ok=True)
    for key in keys:
        out = RUNS / "masks_raw" / f"{key}.npz"
        img = Image.open(original(key)).convert("RGB")
        masks, names, scores, done = [], [], [], []
        if out.exists():                      # words added to the vocabulary later are run on top of the stored ones
            m0, n0, s0 = load_raw(key)
            done = np.load(out)["words"].tolist()
            masks, names, scores = list(m0), n0.tolist(), s0.tolist()
        todo = [w for w in WORDS if w not in done]
        if not todo:
            continue
        t = time.time()
        for word in todo:
            for it in segment_phrase(img, word, threshold=THRESH, max_instances=MAX_INSTANCES):
                masks.append(it["mask"]), names.append(word), scores.append(it["score"])
        m = np.array(masks, bool).reshape(len(masks), img.height * img.width)   # also when no word hits
        np.savez_compressed(out, masks=np.packbits(m, axis=1), names=np.array(names), scores=np.array(scores, np.float32),
                            shape=np.array([img.height, img.width]), words=np.array(done + todo))
        cover = m.any(0).mean() if len(m) else 0.0
        print(f"{key}: {len(masks)} masks, {len(set(names))} words, {100 * cover:.0f}% covered, {time.time() - t:.0f}s", flush=True)

if __name__ == "__main__":
    main(sys.argv[1:])
