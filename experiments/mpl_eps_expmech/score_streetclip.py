"""Second attacker: StreetCLIP zero-shot over the same 138 gallery labels, on the SAME releases.

Logits = logit_scale * cos(image, text(label)), exact label strings, no template (as in the
repo's StreetCLIP adapter); softmax at temperature 1 gives the belief. Rows are written to
scores_streetclip.jsonl with the logits in the "rewards" field, so scores.load(...,
attacker="streetclip") reads them exactly like GeoRanker's table.
Run: <python3.12> experiments/mpl_eps_expmech/score_streetclip.py --stage e1 --category environment
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime  # noqa: E402

runtime.activate("streetclip")

import torch  # noqa: E402
from PIL import Image  # noqa: E402

import data  # noqa: E402
from scores import SLUG, release_path  # noqa: E402


class StreetClip:
    def __init__(self, labels):
        from transformers import CLIPModel, CLIPProcessor
        self.model = CLIPModel.from_pretrained(str(runtime.STREETCLIP), local_files_only=True,
                                               dtype=torch.float32).eval().to("cuda")
        self.proc = CLIPProcessor.from_pretrained(str(runtime.STREETCLIP), local_files_only=True, use_fast=False)
        with torch.no_grad():
            t = self.proc(text=labels, return_tensors="pt", padding=True).to("cuda")
            f = self._proj(self.model.get_text_features(**t))
            self.text = f / f.norm(dim=-1, keepdim=True)
        self.scale = self.model.logit_scale.exp()

    @staticmethod
    def _proj(v):
        return v if torch.is_tensor(v) else v.pooler_output

    @torch.no_grad()
    def logits(self, image):
        px = self.proc(images=[image], return_tensors="pt")["pixel_values"].to("cuda")
        f = self._proj(self.model.get_image_features(pixel_values=px))
        f = f / f.norm(dim=-1, keepdim=True)
        return (self.scale * f @ self.text.T)[0].double().cpu().tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["e0", "e1", "c1", "b1"], required=True)
    ap.add_argument("--category", choices=list(SLUG), required=True)
    args = ap.parse_args()
    out = runtime.RUNS / args.stage / SLUG[args.category]
    plan = json.loads((out / "jobs.json").read_text(encoding="utf-8"))["images"]
    path = out / "scores_streetclip.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(line)["key"] for line in path.read_text(encoding="utf-8").splitlines()}
    scorer = StreetClip([g["label"] for g in data.load_gallery()])
    images = {r["image_id"]: r for r in data.load_images()}
    t0 = time.time()
    with path.open("a", encoding="utf-8") as fh:
        for item in plan:
            for target, seed in item["jobs"]:
                key = f"{item['image_id']}|{target}|{seed}"
                if key in done:
                    continue
                if target == "original":
                    img = data.load_image(images[item["image_id"]])
                else:
                    p = release_path(out, item["image_id"], target, seed)
                    if not p.exists():
                        continue
                    img = Image.open(p).convert("RGB")
                fh.write(json.dumps(dict(key=key, image_id=item["image_id"], target=target, seed=seed,
                                         rewards=scorer.logits(img))) + "\n")
    print(f"done {path} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
