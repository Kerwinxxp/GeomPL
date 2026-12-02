"""Step 3d (mechanism A): utility of the releases - how much of what the photo showed is still there, against eps.

Why: every eps redraws the same regions in full and the redraw never sees the original content of a region, so the
cost to the photo is the same area at every eps.  For eps to be a privacy-utility knob something must improve as it
grows.  Decided with the user on 2026-10-13; everything below was fixed before any number was computed.

  encoder   the CLIP ViT-H/14 image encoder shipped with IP-Adapter (already on disk): a general image encoder,
            not the attacker.  image_embeds, cosine similarity.
            Caveat known in advance: it is the space the redraw is conditioned in.
  views     whole    the full frame
            regions  only what the mechanism redraws: the frame cropped to the bounding box of the union of the
                     redrawn regions (protected_region of every sensitive region, as in protect_a_render.py), the
                     pixels outside the regions set to gray 127
            Either view is padded to a square with gray 127, then resized to 224 (nothing is cropped away).
  utility   similarity of the release to the original photo in the same view (1 = the original itself)
  anchor    the reference R (the release at eps -> 0) against the original: what a redraw that knows nothing of
            the place keeps

Writes RUNS/<folder>_utility/<key>.npz: files, whole, regions (similarity to the original, one per file), share
(fraction of the frame that is redrawn).  Read by protect_a_utility_analyze.py.

  <uv python 3.12> protect_a_utility.py [--corpus all]      default: loc200, the run adopted on 2026-10-13
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
import common as C  # noqa: E402

C.activate("georanker")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from cue_table import TABLE, load_table  # noqa: E402
from segment import RUNS, original  # noqa: E402

GRAY, SIDE, BATCH = 127, 224, 16


def square(a):
    """Pad an RGB array to a square with gray, -> PIL image SIDE x SIDE."""
    h, w = a.shape[:2]
    s = max(h, w)
    out = np.full((s, s, 3), GRAY, np.uint8)
    out[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = a
    return Image.fromarray(out).resize((SIDE, SIDE), Image.LANCZOS)


def views(a, union, box):
    """-> the two views of an image: whole frame, redrawn regions only."""
    y0, y1, x0, x1 = box
    b = a.copy()
    b[~union] = GRAY
    return square(a), square(b[y0:y1, x0:x1])


def main(folder):
    from render import protected_region  # common/render.py
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    ipa = next((C.HUB / "models--h94--IP-Adapter/snapshots").iterdir())
    enc = CLIPVisionModelWithProjection.from_pretrained(str(ipa / "models/image_encoder"), torch_dtype=torch.float16,
                                                        local_files_only=True).eval().to("cuda")
    proc = CLIPImageProcessor()

    def embed(images):
        out = []
        for i in range(0, len(images), BATCH):
            px = proc(images=images[i:i + BATCH], return_tensors="pt")["pixel_values"].to("cuda", torch.float16)
            with torch.no_grad():
                out.append(torch.nn.functional.normalize(enc(px).image_embeds.float(), dim=1).cpu().numpy())
        return np.concatenate(out)

    dst = RUNS / f"{folder}_utility"
    dst.mkdir(exist_ok=True)
    for p in load_table():
        key = p["key"]
        src = RUNS / folder / key
        if not (src / "meta.json").exists() or (dst / f"{key}.npz").exists():
            continue
        meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
        d = np.load(TABLE / "masks" / f"{key}.npz")
        union = np.logical_or.reduce([protected_region(d["labels"] == j) for j in np.flatnonzero(d["selected"])])
        ys, xs = np.flatnonzero(union.any(1)), np.flatnonzero(union.any(0))
        box = (ys[0], ys[-1] + 1, xs[0], xs[-1] + 1)
        files = [("original.png", original(key)), ("ref.png", src / "ref.png")] + [(n, src / n) for n in meta["releases"]]
        whole, regions = [], []
        for _, f in files:
            a = np.array(Image.open(f).convert("RGB"))
            assert a.shape[:2] == union.shape, (key, f)
            w, r = views(a, union, box)
            whole.append(w)
            regions.append(r)
        ew, er = embed(whole), embed(regions)
        np.savez(dst / f"{key}.npz", files=np.array([n for n, _ in files]), whole=ew @ ew[0], regions=er @ er[0],
                 share=float(union.mean()))
        print("utility", key, len(files), "images", flush=True)


if __name__ == "__main__":
    variant = sys.argv[sys.argv.index("--corpus") + 1] if "--corpus" in sys.argv else "loc200"
    main("protect_a" if variant == "all" else f"protect_a_{variant}")
