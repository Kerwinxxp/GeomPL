"""Step 3g (mechanism A): content cost of the releases - pixel and perceptual distance to the original photo.

Plan A, decided with the user on 2026-10-14: the utility of mechanism A is reported in two parts, the location
utility (protect_a_geo_utility.py, set by eps) and the content cost of redrawing, measured with the metric set of
Wang et al., "Hiding in Plain Sight" (NDSS 2026): PSNR, LPIPS, FID, CLIP-IQA, and description consistency.
This file: PSNR and LPIPS (no download needed).  Description consistency: protect_a_captions.py.  FID and CLIP-IQA:
waiting for the user's decision on downloading their weights.  Fixed before any number was computed:

  images   for every photo the original, the reference R (release at eps -> 0) and all 36 releases (9 eps x 4)
  views    whole    every pixel of the frame
           regions  only the pixels the mechanism redraws (union of protected_region of the sensitive regions,
                    as in protect_a_render.py)
  PSNR     dB, against the original, RGB uint8 at full resolution, peak 255; regions: MSE over the region pixels
  LPIPS    AlexNet, v0.1 (lpips package, weights on disk), against the original, both resized to a long side of
           512 (the resolution the redraw is generated at); whole = mean of the spatial LPIPS map, regions = its
           mean over the region pixels (mask resized nearest)
  per photo and eps: mean over the 4 releases; over photos: median and quartiles (protect_a_content_analyze.py)

Writes RUNS/<folder>_content/<key>.npz: files, psnr_whole, psnr_regions, lpips_whole, lpips_regions.

  <uv python 3.12> protect_a_content_cost.py [--corpus all]      default: loc200
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
import common as C  # noqa: E402

C.activate("streetclip")                     # torchvision + scipy, which the lpips package imports
sys.path.insert(0, str(repo_paths.ROOT / "experiments/image_utility/lpips_pilot/_deps"))  # lpips package

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from cue_table import TABLE, load_table  # noqa: E402
from segment import RUNS, original  # noqa: E402

LONG = 512


def psnr(a, b, m=None):
    d = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    mse = d[m].mean() if m is not None else d.mean()
    return float(10 * np.log10(255.0 ** 2 / mse)) if mse > 0 else float("inf")


def main(folder):
    import lpips
    from render import protected_region  # common/render.py

    net = lpips.LPIPS(net="alex", version="0.1", spatial=True, verbose=False).eval().to("cuda")
    for q in net.parameters():
        q.requires_grad_(False)
    dst = RUNS / f"{folder}_content"
    dst.mkdir(exist_ok=True)
    for p in load_table():
        key = p["key"]
        src = RUNS / folder / key
        if not (src / "meta.json").exists() or (dst / f"{key}.npz").exists():
            continue
        meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
        d = np.load(TABLE / "masks" / f"{key}.npz")
        union = np.logical_or.reduce([protected_region(d["labels"] == j) for j in np.flatnonzero(d["selected"])])
        orig = np.array(Image.open(original(key)).convert("RGB"))
        H, W = union.shape
        s = LONG / max(H, W)
        size = (max(1, round(W * s)), max(1, round(H * s)))
        small = torch.from_numpy(np.array(Image.fromarray(union).resize(size, Image.NEAREST))).to("cuda")

        def tensor(a):
            x = np.asarray(Image.fromarray(a).resize(size, Image.LANCZOS), np.float32) / 127.5 - 1
            return torch.from_numpy(x).permute(2, 0, 1)[None].to("cuda")

        t0 = tensor(orig)
        files = ["ref.png"] + list(meta["releases"])
        out = {k: [] for k in ("psnr_whole", "psnr_regions", "lpips_whole", "lpips_regions")}
        for n in files:
            a = np.array(Image.open(src / n).convert("RGB"))
            assert a.shape == orig.shape, (key, n)
            out["psnr_whole"].append(psnr(a, orig))
            out["psnr_regions"].append(psnr(a, orig, union))
            with torch.no_grad():
                mp = net(tensor(a), t0)[0, 0]
            out["lpips_whole"].append(float(mp.mean()))
            out["lpips_regions"].append(float(mp[small].mean()))
        np.savez(dst / f"{key}.npz", files=np.array(files), **{k: np.array(v) for k, v in out.items()})
        print("content", key, len(files), "images", flush=True)


if __name__ == "__main__":
    variant = sys.argv[sys.argv.index("--corpus") + 1] if "--corpus" in sys.argv else "loc200"
    main("protect_a" if variant == "all" else f"protect_a_{variant}")
