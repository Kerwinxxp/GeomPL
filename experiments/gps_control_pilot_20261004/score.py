"""Score generated images over the 150-location support.

  --model georanker   (GeoRanker env)  fast prefix-cached scorer, labels = display names
  --model streetclip  (StreetCLIP env) zero-shot over the 150 display names
  --model geoclip     (StreetCLIP env) GeoCLIP over the 150 GPS points (it built two arms: biased)
Writes RUNS/<stage>/scores_<model>.npz with file names and raw logits (n, 150).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["georanker", "streetclip", "geoclip"])
    ap.add_argument("--stage", default="stage1")
    a = ap.parse_args()
    C.activate("georanker" if a.model == "georanker" else "streetclip")
    import numpy as np
    import torch
    from PIL import Image
    gallery = json.loads(C.GALLERY.read_text(encoding="utf-8"))
    folder = C.RUNS / a.stage
    files = sorted(p for p in folder.glob("*.png") if "__" in p.name)
    out = folder / f"scores_{a.model}.npz"
    done = dict(np.load(out, allow_pickle=False)) if out.exists() else None
    known = {} if done is None else dict(zip(done["files"], done["logits"]))
    todo = [p for p in files if p.name not in known]
    if a.model == "georanker":
        import georanker_fast as G
        cands = [{"label": g["display_name"], "gps": g["gps"]} for g in gallery]
        for i, p in enumerate(todo):
            known[p.name] = np.array(G.score_gallery(Image.open(p).convert("RGB"), cands), float)
            if i % 20 == 0:
                print("georanker", i, len(todo), flush=True)
    elif a.model == "streetclip":
        from transformers import CLIPModel, CLIPProcessor
        snap = next((C.HUB / "models--geolocal--StreetCLIP/snapshots").iterdir())
        model = CLIPModel.from_pretrained(str(snap), torch_dtype=torch.float32).eval().to("cuda")
        proc = CLIPProcessor.from_pretrained(str(snap))
        texts = [g["display_name"] for g in gallery]
        with torch.no_grad():
            t = proc(text=texts, return_tensors="pt", padding=True).to("cuda")
            tf = model.get_text_features(**t)
            tf = torch.nn.functional.normalize(tf if torch.is_tensor(tf) else tf.pooler_output, dim=-1)
            for p in todo:
                px = proc(images=[Image.open(p).convert("RGB")], return_tensors="pt")["pixel_values"].to("cuda")
                imf = model.get_image_features(pixel_values=px)
                imf = imf if torch.is_tensor(imf) else imf.pooler_output
                known[p.name] = (model.logit_scale.exp() * torch.nn.functional.normalize(imf, dim=-1) @ tf.T
                                 )[0].double().cpu().numpy()
    else:
        from experiments.attacker_geoclip.adapter import GeoClipScorer
        geo = GeoClipScorer([{"gps": g["gps"]} for g in gallery])
        for p in todo:
            known[p.name] = np.array(geo.score([Image.open(p).convert("RGB")])[0], float)
    names = sorted(known)
    np.savez_compressed(out, files=np.array(names), logits=np.array([known[n] for n in names]))
    print("saved", out, len(names), flush=True)


if __name__ == "__main__":
    main()
