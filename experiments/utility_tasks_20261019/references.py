"""Two reference releases that give the utility measures a scale (decided with the user on 2026-10-20).

The utility of mechanism A has two parts: the location utility, set by eps, and a content cost that is the same at
every eps (every eps redraws the same regions).  A level such as "57% of the objects kept" has no scale on its own.
Two references, fixed before any number was computed:

  jpeg90   the original re-encoded once as JPEG, quality 90, PIL defaults otherwise (4:2:0 chroma subsampling), read
           back.  What a photo platform's recompression does: how far an answer moves when the photo is essentially
           unchanged (the floor of the measure's own instability).
  gray     the original with the redrawn pixels U set to gray 127 (U as in tasks.py: union of protected_region of the
           sensitive regions, exactly the pixels the mechanism redraws).  Removing the sensitive regions instead of
           redrawing them.
  One image per photo each (deterministic, no draws), for the 200 protected photos.

Measures: every utility measure of fig_all_utility except the decoy distance (no decoy), computed exactly as for the
releases, with the same models and settings:
  tasks         scene / objects / attributes (tasks.py), agreement as in analyze.py, against the original's output
                stored by the main run (the same reference answer as the releases)
  CLIP          similarity, whole frame and redrawn regions (views and encoder of protect_a_utility.py)
  PSNR, LPIPS   whole frame and redrawn regions (protect_a_content_cost.py)
  captions      Qwen2-VL description (protect_a_captions.py settings), BERTScore F1 and ROUGE-L F1 against the
                original's caption stored by the captions run
  geotag        GeoCLIP top-1 over the 100K gallery (protect_a_coarse_utility.py), within 750 / 2500 km
Check: the original is run again through the same code next to the references; for the tasks and the geotag its
agreement with the stored original output is reported (expected 100% where the model is deterministic).
Summary and comparison: analyze_references.py.

Writes RUNS/references/{jpeg90,gray}/ (images), RUNS/references/{scene,objects,attributes,clip,captions,content,
coarse}/<key>.*.

  <uv python 3.12> references.py make | gr | sc      make: images; gr: tasks, CLIP, captions; sc: PSNR, LPIPS, geotag
"""
import os
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP_A = HERE.parent / "attacker_first_20261011"
STAGE = sys.argv[1] if len(sys.argv) > 1 else "make"
sys.path.insert(0, str(HERE.parent / "cue_scale_pilot_20261005"))
import common as C  # noqa: E402

C.activate("georanker" if STAGE == "gr" else "streetclip")
sys.path.insert(0, str(EXP_A))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from cue_table import TABLE, load_table  # noqa: E402
from segment import RUNS as RUNS_A, original  # noqa: E402

RUNS = Path(os.environ.get("GEOBAYES_RUNS", "D:/GeoBayes_runs")) / "utility_tasks_20261019"
REF = RUNS / "references"
RELEASES = RUNS_A / "protect_a_loc200"
GRAY = 127


def keys():
    return [p["key"] for p in load_table() if (RELEASES / p["key"] / "meta.json").exists()]


def redrawn(key):
    from render import protected_region  # experiments/mpl_eps_expmech
    d = np.load(TABLE / "masks" / f"{key}.npz")
    return np.logical_or.reduce([protected_region(d["labels"] == j) for j in np.flatnonzero(d["selected"])])


def files(key):
    """The original (the check), then the two references."""
    return [("original.png", original(key)), ("jpeg90.jpg", REF / "jpeg90" / f"{key}.jpg"),
            ("gray.png", REF / "gray" / f"{key}.png")]


def make():
    for d in ("jpeg90", "gray"):
        (REF / d).mkdir(parents=True, exist_ok=True)
    for k in keys():
        a = np.array(Image.open(original(k)).convert("RGB"))
        j, g = REF / "jpeg90" / f"{k}.jpg", REF / "gray" / f"{k}.png"
        if not j.exists():
            Image.fromarray(a).save(j, format="JPEG", quality=90)
        if not g.exists():
            U = redrawn(k)
            assert U.shape == a.shape[:2], k
            b = a.copy()
            b[U] = GRAY
            Image.fromarray(b).save(g)
    print("== make done", flush=True)


def loop(name, todo, ext, fn):
    dst = REF / name
    dst.mkdir(parents=True, exist_ok=True)
    todo = [k for k in todo if not (dst / f"{k}{ext}").exists()]
    t0 = time.time()
    for n, k in enumerate(todo, 1):
        fn(k, dst / f"{k}{ext}")
        if n % 20 == 0 or n == len(todo):
            print(f"{name} {n}/{len(todo)} {(time.time() - t0) / n:.1f} s per photo", flush=True)


def gr():
    import torch
    import tasks as T
    import protect_a_captions as CP
    import protect_a_utility as UT
    ks = keys()

    m = T.Scene()
    loop("scene", ks, ".npz", lambda k, f: np.savez_compressed(f, **m(k, files(k))))
    m = T.Objects()
    loop("objects", ks, ".npz", lambda k, f: np.savez_compressed(f, **m(k, files(k))))
    del m
    torch.cuda.empty_cache()

    m = T.Attributes()
    loop("attributes", ks, ".json", lambda k, f: f.write_text(json.dumps(m(k, files(k)), indent=1), encoding="utf-8"))

    def captions(k, f):                       # the describer of protect_a_captions.py: same model and settings
        caps = CP.caption(m.m, m.proc, [p for _, p in files(k)])
        f.write_text(json.dumps(dict(zip([n for n, _ in files(k)], caps)), indent=1), encoding="utf-8")
    loop("captions", ks, ".json", captions)
    del m
    torch.cuda.empty_cache()
    bs = CP.BertScore()
    stored = RUNS_A / "protect_a_loc200_captions"

    def scores(k, f):
        caps = json.loads((REF / "captions" / f"{k}.json").read_text(encoding="utf-8"))
        ref = json.loads((stored / f"{k}.json").read_text(encoding="utf-8"))["original.png"]
        f.write_text(json.dumps({n: dict(bertscore_f1=bs.f1(c, ref), rougeL_f1=CP.rouge_l(c, ref))
                                 for n, c in caps.items()}), encoding="utf-8")
    loop("captions", ks, "_scores.json", scores)
    del bs
    torch.cuda.empty_cache()

    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
    ipa = next((C.HUB / "models--h94--IP-Adapter/snapshots").iterdir())
    enc = CLIPVisionModelWithProjection.from_pretrained(str(ipa / "models/image_encoder"), torch_dtype=torch.float16,
                                                        local_files_only=True).eval().to("cuda")
    proc = CLIPImageProcessor()

    def embed(images):
        px = proc(images=images, return_tensors="pt")["pixel_values"].to("cuda", torch.float16)
        with torch.no_grad():
            return torch.nn.functional.normalize(enc(px).image_embeds.float(), dim=1).cpu().numpy()

    def clip(k, f):                           # views of protect_a_utility.py; similarity to the original
        U = redrawn(k)
        ys, xs = np.flatnonzero(U.any(1)), np.flatnonzero(U.any(0))
        box = (ys[0], ys[-1] + 1, xs[0], xs[-1] + 1)
        v = [UT.views(np.array(Image.open(p).convert("RGB")), U, box) for _, p in files(k)]
        ew, er = embed([a for a, _ in v]), embed([b for _, b in v])
        np.savez(f, files=np.array([n for n, _ in files(k)]), whole=ew @ ew[0], regions=er @ er[0])
    loop("clip", ks, ".npz", clip)
    print("== gr done", flush=True)


def sc():
    import torch
    import protect_a_content_cost as CC      # also puts the lpips package on the path
    import protect_a_coarse_utility as CO
    import lpips
    ks = keys()

    net = lpips.LPIPS(net="alex", version="0.1", spatial=True, verbose=False).eval().to("cuda")
    for q in net.parameters():
        q.requires_grad_(False)

    def content(k, f):                        # as protect_a_content_cost.py
        U = redrawn(k)
        orig = np.array(Image.open(original(k)).convert("RGB"))
        H, W = U.shape
        s = CC.LONG / max(H, W)
        size = (max(1, round(W * s)), max(1, round(H * s)))
        small = torch.from_numpy(np.array(Image.fromarray(U).resize(size, Image.NEAREST))).to("cuda")

        def tensor(a):
            x = np.asarray(Image.fromarray(a).resize(size, Image.LANCZOS), np.float32) / 127.5 - 1
            return torch.from_numpy(x).permute(2, 0, 1)[None].to("cuda")
        t0 = tensor(orig)
        out = {q: [] for q in ("psnr_whole", "psnr_regions", "lpips_whole", "lpips_regions")}
        for _, p in files(k):
            a = np.array(Image.open(p).convert("RGB"))
            assert a.shape == orig.shape, (k, p)
            out["psnr_whole"].append(CC.psnr(a, orig))
            out["psnr_regions"].append(CC.psnr(a, orig, U))
            with torch.no_grad():
                mp = net(tensor(a), t0)[0, 0]
            out["lpips_whole"].append(float(mp.mean()))
            out["lpips_regions"].append(float(mp[small].mean()))
        np.savez(f, files=np.array([n for n, _ in files(k)]), **{q: np.array(v) for q, v in out.items()})
    loop("content", ks, ".npz", content)
    del net
    torch.cuda.empty_cache()

    gallery = np.loadtxt(CO.PACKAGE / "model/gps_gallery/coordinates_100K.csv", delimiter=",", skiprows=1)
    geo = CO.GeoClipScorer([{"gps": [0.0, 0.0]}])
    with torch.no_grad():
        loc = torch.cat([torch.nn.functional.normalize(
            geo.location(torch.tensor(gallery[i:i + 20000], dtype=torch.float32, device="cuda")), dim=1)
            for i in range(0, len(gallery), 20000)])
    gps = {p["key"]: p["gps"] for p in load_table()}

    def coarse(k, f):                         # as protect_a_coarse_utility.py
        with torch.no_grad():
            top = [int((geo._image_features(geo.pixels([Image.open(p).convert("RGB")])) @ loc.T).argmax())
                   for _, p in files(k)]
        pred = gallery[top]
        np.savez(f, files=np.array([n for n, _ in files(k)]), pred=pred,
                 err_km=C.haversine_km(np.asarray(gps[k], float), pred))
    loop("coarse", ks, ".npz", coarse)
    print("== sc done", flush=True)


if __name__ == "__main__":
    {"make": make, "gr": gr, "sc": sc}[STAGE]()
