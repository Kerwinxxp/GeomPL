"""Embed the public corpus and the 150 locations (StreetCLIP env: torch + transformers + geoclip).

Writes RUNS/emb.npz with
  ids        corpus image ids (YFCC4k with GPS)
  gps        corpus GPS (lat, lon)
  g          GeoCLIP image embeddings, normalized (n, 512)
  h          IP-Adapter ViT-H image_embeds, raw (n, 1024)
  loc_gps    150 location GPS (gallery order)
  e          GeoCLIP location embeddings of the 150 locations, normalized (150, 512)
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

C.activate("streetclip")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection  # noqa: E402

from experiments.attacker_geoclip.adapter import GeoClipScorer  # noqa: E402


def corpus():
    rows = []
    with open(C.CORPUS_META, encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh):
            p = C.CORPUS_DIR / r["IMG_ID"]
            try:
                lat, lon = float(r["LAT"]), float(r["LON"])
            except ValueError:
                continue
            if p.exists():
                rows.append((r["IMG_ID"], lat, lon))
    return rows


def main():
    C.RUNS.mkdir(parents=True, exist_ok=True)
    rows = corpus()
    print("corpus images with GPS:", len(rows), flush=True)
    gallery = json.loads(C.GALLERY.read_text(encoding="utf-8"))
    geo = GeoClipScorer([{"gps": g["gps"]} for g in gallery])
    enc = CLIPVisionModelWithProjection.from_pretrained(str(C.IPA / "models/image_encoder"),
                                                        torch_dtype=torch.float16).eval().to("cuda")
    proc = CLIPImageProcessor()
    g_all, h_all, keep = [], [], []
    for start in range(0, len(rows), 32):
        batch = rows[start:start + 32]
        imgs = []
        for r in batch:
            try:
                imgs.append(Image.open(C.CORPUS_DIR / r[0]).convert("RGB"))
                keep.append(r)
            except Exception as err:  # unreadable file: skip, record nothing
                print("skip", r[0], err, flush=True)
        with torch.no_grad():
            g = geo._image_features(geo.pixels(imgs)).float().cpu().numpy()
            px = proc(images=imgs, return_tensors="pt")["pixel_values"].to("cuda", torch.float16)
            h = enc(px).image_embeds.float().cpu().numpy()
        g_all.append(g)
        h_all.append(h)
        if start % 640 == 0:
            print("embedded", start + len(batch), flush=True)
    with torch.no_grad():
        e = geo.gps_features.float().cpu().numpy()
    np.savez_compressed(C.RUNS / "emb.npz", ids=np.array([r[0] for r in keep]),
                        gps=np.array([[r[1], r[2]] for r in keep]), g=np.concatenate(g_all),
                        h=np.concatenate(h_all), loc_gps=np.array([g["gps"] for g in gallery]), e=e)
    print("saved", C.RUNS / "emb.npz", len(keep), flush=True)


if __name__ == "__main__":
    main()
