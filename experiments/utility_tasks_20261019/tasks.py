"""Downstream-task utility of the mechanism-A releases (loc200 run of experiments/attacker_first_20261011).

Decided with the user on 2026-10-19.  The location utility (coarse geotagging, decoy distance) and the content cost
(CLIP similarity, PSNR/LPIPS, caption consistency) are already measured in attacker_first_20261011.  This experiment
asks whether a task someone runs on the released photo still gets the answer it gets on the original.
Everything below was fixed before any number was computed.

  images     for each of the 200 protected photos: the original, the reference R (release at eps -> 0, ref.png) and
             the 36 releases (9 eps x 4 draws) of RUNS_A/protect_a_loc200/<key>/: 7,600 images
  reference  im2gps3k has no labels for these tasks, so the task's output on the original is the reference answer;
             the utility of a release is its agreement with the original's output (1 = same answer).  This measures
             whether the answer survives the release, not whether it is correct.
  redrawn    U = union over the photo's sensitive regions of protected_region(mask) (mpl_eps_expmech/render.py),
             the pixels the mechanism redraws, as in protect_a_content_cost.py.  Outside U the release is the original.

  scene      Places365 scene recognition, zero-shot CLIP ViT-L/14 (openai/clip-vit-large-patch14, on disk; a general
             image-text model, not the attacker, although GeoCLIP is built on the same image backbone).
             labels  the 365 categories of categories_places365.txt (CSAILVision/places365, downloaded 2026-10-19,
                     sha256 2affba63...); name = path without the leading letter, "_" and "/" -> " "
                     (/a/apartment_building/outdoor -> "apartment building outdoor")
             prompt  "a photo of a {name}." (single template)
             image   the CLIP processor's default (short side 224, centre crop 224)
             output  softmax over the 365 labels (CLIP logit scale)
             indoor/outdoor from IO_places365.txt (same source, sha256 49f8c7fb...): p(indoor) = sum of the
                     probabilities of the categories marked 1; indoor iff p(indoor) > 0.5
  objects    COCO object detection, Grounding DINO base (IDEA-Research/grounding-dino-base, on disk)
             vocabulary  the 80 COCO categories, in 4 fixed prompts of 20 categories (COCO order), each prompt
                         "name . name . ... ." (keeps every prompt under the 256-token text limit)
             image       the processor's default (short side 800, long side at most 1333), fp32
             class score of a query box for a category = max over the category's tokens of sigmoid(logit);
             a box gets its best category and is kept if that score >= 0.35 (box threshold of the Grounding DINO
             repository); boxes of the 4 prompts pooled, then non-maximum suppression per category at IoU 0.5
             inside U   a box is inside if at least half of its area lies in U, otherwise outside
  attributes visual question answering, Qwen2-VL-7B-Instruct (on disk), configured as protect_a_captions.py: 4-bit NF4
             (bf16 compute), images at most 448 x 448 pixels, greedy decoding; at most 48 new tokens; prompt QUESTIONS
             below, one answer per line.  An answer is the longest option string found in its line (case-insensitive);
             a missing line or no option found -> "invalid", which is kept as a value of its own.

Writes RUNS/<task>/<key>.npz (scene: files, prob float16 [38, 365]; objects: files and, per file, boxes/labels/scores
in original pixels) and RUNS/attributes/<key>.json ({file: {raw, answers}}).  The agreement measures are defined in
analyze.py.

  <uv python 3.12> tasks.py scene|objects|attributes [--limit N] [--keys k1,k2]       resumable
"""
import os
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP_A = HERE.parent / "attacker_first_20261011"
sys.path.insert(0, str(HERE.parent / "cue_scale_pilot_20261005"))
import common as C  # noqa: E402

C.activate("georanker")
sys.path.insert(0, str(EXP_A))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from cue_table import TABLE, load_table  # noqa: E402
from segment import RUNS as RUNS_A, original  # noqa: E402

RUNS = Path(os.environ.get("GEOBAYES_RUNS", "D:/GeoBayes_runs")) / "utility_tasks_20261019"
RELEASES = RUNS_A / "protect_a_loc200"
PLACES = RUNS / "places365"

COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
        "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
        "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
        "hair drier", "toothbrush"]
CHUNK, BOX_T, NMS_IOU = 20, 0.35, 0.5

QUESTIONS = [
    ("indoor_outdoor", "Is the photo taken indoors or outdoors?", ["indoors", "outdoors"]),
    ("time_of_day", "What time of day is it?", ["day", "night", "dawn or dusk", "unclear"]),
    ("weather", "What is the weather?", ["sunny", "cloudy", "rainy", "snowy", "foggy", "unclear"]),
    ("season", "What season is it?", ["spring", "summer", "autumn", "winter", "unclear"]),
    ("people", "How many people are visible?", ["0", "1", "2", "3-5", "6 or more"]),
    ("subject", "What is the main subject of the photo?",
     ["landscape", "city or street", "building", "people", "animal", "vehicle", "food", "object", "interior",
      "event"]),
]
PROMPT = ("Answer each question about this photo with exactly one of the given options.\n"
          + "\n".join(f"{i + 1}. {q} ({' / '.join(o)})" for i, (_, q, o) in enumerate(QUESTIONS))
          + f"\nReply with {len(QUESTIONS)} lines, in the form '1: answer'.")
MAX_PIXELS, MAX_NEW = 448 * 448, 48


def photo_files(key):
    """[(name, path)]: original, R, then the releases in meta order."""
    meta = json.loads((RELEASES / key / "meta.json").read_text(encoding="utf-8"))
    return [("original.png", original(key)), ("ref.png", RELEASES / key / "ref.png")] + \
        [(n, RELEASES / key / n) for n in meta["releases"]]


def redrawn(key):
    """U: the pixels the mechanism redraws (as in protect_a_content_cost.py)."""
    from render import protected_region  # experiments/mpl_eps_expmech
    d = np.load(TABLE / "masks" / f"{key}.npz")
    return np.logical_or.reduce([protected_region(d["labels"] == j) for j in np.flatnonzero(d["selected"])])


def places_labels():
    names = [re.sub(r"[_/]", " ", ln.split()[0][3:]) for ln in
             (PLACES / "categories_places365.txt").read_text().splitlines() if ln.strip()]
    io = [int(ln.split()[1]) for ln in (PLACES / "IO_places365.txt").read_text().splitlines() if ln.strip()]
    assert len(names) == len(io) == 365
    return names, np.array(io)


# ---------------------------------------------------------------------------------------------------- scene
class Scene:
    def __init__(self):
        from transformers import CLIPModel, CLIPProcessor
        self.m = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").eval().to("cuda")
        self.proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
        names, _ = places_labels()
        with torch.no_grad():
            t = self.proc(text=[f"a photo of a {n}." for n in names], return_tensors="pt", padding=True).to("cuda")
            self.text = torch.nn.functional.normalize(self.m.get_text_features(**t), dim=-1)

    @torch.no_grad()
    def __call__(self, key, files=None):            # files: [(name, path)], default the main run's
        files = files or photo_files(key)
        probs = []
        for i in range(0, len(files), 16):
            ims = [Image.open(p).convert("RGB") for _, p in files[i:i + 16]]
            x = self.proc(images=ims, return_tensors="pt").to("cuda")
            v = torch.nn.functional.normalize(self.m.get_image_features(**x), dim=-1)
            probs.append((self.m.logit_scale.exp() * v @ self.text.T).softmax(-1).float().cpu().numpy())
        return dict(files=np.array([n for n, _ in files]), prob=np.concatenate(probs).astype(np.float16))


# -------------------------------------------------------------------------------------------------- objects
class Objects:
    def __init__(self):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        name = "IDEA-Research/grounding-dino-base"
        self.m = AutoModelForZeroShotObjectDetection.from_pretrained(name).eval().to("cuda")
        self.proc = AutoProcessor.from_pretrained(name)
        self.prompts, self.spans = [], []          # per prompt: text, [(category index, token indices)]
        for c0 in range(0, len(COCO), CHUNK):
            cats = list(range(c0, min(c0 + CHUNK, len(COCO))))
            text, pos = "", []
            for c in cats:
                pos.append((c, len(text), len(text) + len(COCO[c])))
                text += COCO[c] + " . "
            text = text.strip()
            enc = self.proc.tokenizer(text, return_offsets_mapping=True)
            assert len(enc["input_ids"]) <= 256, len(enc["input_ids"])
            off = enc["offset_mapping"]
            spans = [(c, [t for t, (a, b) in enumerate(off) if b > a and a >= s and b <= e]) for c, s, e in pos]
            assert all(t for _, t in spans), text
            self.prompts.append(text)
            self.spans.append(spans)

    @torch.no_grad()
    def detect(self, im):
        from torchvision.ops import batched_nms
        W, H = im.size
        n = len(self.prompts)                      # the image is preprocessed once and repeated for the 4 prompts
        x = dict(self.proc.image_processor(im, return_tensors="pt"))
        x = {k: v.repeat(n, *[1] * (v.dim() - 1)) for k, v in x.items()}
        x.update(self.proc.tokenizer(self.prompts, return_tensors="pt", padding=True))
        out = self.m(**{k: v.to("cuda") for k, v in x.items()})
        sig = out.logits.sigmoid()                                     # [prompts, queries, 256]
        boxes, labels, scores = [], [], []
        for k, spans in enumerate(self.spans):
            cs = torch.stack([sig[k][:, t].max(-1).values for _, t in spans], -1)       # [queries, categories]
            s, j = cs.max(-1)
            keep = s >= BOX_T
            cx, cy, w, h = out.pred_boxes[k][keep].unbind(-1)
            boxes.append(torch.stack([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H], -1))
            labels.append(torch.tensor([spans[i][0] for i in j[keep].tolist()], dtype=torch.long, device="cuda"))
            scores.append(s[keep])
        b, lab, s = torch.cat(boxes), torch.cat(labels), torch.cat(scores)
        k = batched_nms(b, s, lab, NMS_IOU)
        return b[k].cpu().numpy().astype(np.float32), lab[k].cpu().numpy(), s[k].cpu().numpy().astype(np.float32)

    def __call__(self, key, files=None):            # files: [(name, path)], default the main run's
        files = files or photo_files(key)
        out = dict(files=np.array([n for n, _ in files]))
        for i, (_, p) in enumerate(files):
            b, lab, s = self.detect(Image.open(p).convert("RGB"))
            out[f"boxes_{i}"], out[f"labels_{i}"], out[f"scores_{i}"] = b, lab, s
        return out


# ----------------------------------------------------------------------------------------------- attributes
def parse(raw):
    lines = {}
    for ln in raw.splitlines():
        mt = re.match(r"\s*(\d+)\s*[:.)]\s*(.*)", ln)
        if mt:
            lines.setdefault(int(mt.group(1)), mt.group(2).lower())
    ans = {}
    for i, (q, _, opts) in enumerate(QUESTIONS):
        t = lines.get(i + 1, "")
        hit = [o for o in sorted(opts, key=len, reverse=True)
               if re.search(r"(?<![a-z0-9])" + re.escape(o) + r"(?![a-z0-9])", t)]
        ans[q] = hit[0] if hit else "invalid"
    return ans


class Attributes:
    def __init__(self, batch=8):
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        self.m = Qwen2VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2-VL-7B-Instruct", quantization_config=q, attn_implementation="sdpa", device_map="cuda").eval()
        self.proc = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-7B-Instruct", max_pixels=MAX_PIXELS, use_fast=True)
        self.proc.tokenizer.padding_side = "left"
        self.batch = batch

    @torch.no_grad()
    def __call__(self, key, files=None):            # files: [(name, path)], default the main run's
        from qwen_vl_utils import process_vision_info
        files = files or photo_files(key)
        raws = []
        for i in range(0, len(files), self.batch):
            msgs = [[{"role": "user", "content": [{"type": "image", "image": str(p), "max_pixels": MAX_PIXELS},
                                                  {"type": "text", "text": PROMPT}]}] for _, p in files[i:i + self.batch]]
            texts = [self.proc.apply_chat_template(x, tokenize=False, add_generation_prompt=True) for x in msgs]
            imgs, _ = process_vision_info(msgs)
            inp = self.proc(text=texts, images=imgs, padding=True, return_tensors="pt").to("cuda")
            gen = self.m.generate(**inp, max_new_tokens=MAX_NEW, do_sample=False)
            raws += [t.strip() for t in self.proc.batch_decode(gen[:, inp["input_ids"].shape[1]:],
                                                               skip_special_tokens=True)]
        return {n: dict(raw=r, answers=parse(r)) for (n, _), r in zip(files, raws)}


def keys():
    return [p["key"] for p in load_table() if (RELEASES / p["key"] / "meta.json").exists()]


def main(task, todo):
    dst = RUNS / task
    dst.mkdir(parents=True, exist_ok=True)
    ext = ".json" if task == "attributes" else ".npz"
    todo = [k for k in todo if not (dst / f"{k}{ext}").exists()]
    if not todo:
        print(f"== {task}: nothing to do", flush=True)
        return
    run = {"scene": Scene, "objects": Objects, "attributes": Attributes}[task]()
    t0 = time.time()
    for n, k in enumerate(todo, 1):
        out = run(k)
        if task == "attributes":
            (dst / f"{k}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        else:
            np.savez_compressed(dst / f"{k}.npz", **out)
        el = time.time() - t0
        print(f"{task} {k} ({n}/{len(todo)}) {el / n:.1f} s per photo, ~{el / n * (len(todo) - n) / 60:.0f} min left",
              flush=True)
    print(f"== {task} done", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    ks = a[a.index("--keys") + 1].split(",") if "--keys" in a else keys()
    if "--limit" in a:
        ks = ks[:int(a[a.index("--limit") + 1])]
    main(a[0], ks)
