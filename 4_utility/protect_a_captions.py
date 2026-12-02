"""Step 3h (mechanism A): content cost - description consistency between the release and the original photo.

Part of plan A (see protect_a_content_cost.py).  Follows GeoShield (Liu et al. 2025) and Wang et al. (NDSS 2026):
a vision-language model describes the original and the protected image, and the two descriptions are compared.
Fixed before any number was computed (2026-10-14):

  describer   Qwen2-VL-7B-Instruct, already on disk, 4-bit NF4 (bf16 compute) as in belief_elicit, images at most
              448 x 448 pixels, greedy decoding, at most 80 new tokens
  prompt      "Describe this photo in two sentences."
  images      the original, the reference R and the releases.  All 36 releases if the timing test (one photo)
              puts the full run at 3 h or less, otherwise draw 0 only (9 releases per photo); decided on time alone.
  compare     caption of a release against the caption of the original:
              BERTScore F1  roberta-large (on disk), layer 17, no idf, no baseline rescaling (the defaults of the
                            bert_score package for English), special tokens left out
              ROUGE-L F1    longest common subsequence of lower-case alphanumeric word tokens
  per photo and eps: mean over the releases captioned; over photos: median (protect_a_content_analyze.py)

Writes RUNS/<folder>_captions/<key>.json: {file: caption} and RUNS/<folder>_captions/<key>_scores.json:
{file: {bertscore_f1, rougeL_f1}}.

  <uv python 3.12> protect_a_captions.py [--corpus all] [--draw0] [--limit N]     default: loc200
"""
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
import common as C  # noqa: E402

C.activate("georanker")

import torch  # noqa: E402

from cue_table import load_table  # noqa: E402
from segment import RUNS, original  # noqa: E402

PROMPT = "Describe this photo in two sentences."
MAX_PIXELS, MAX_NEW = 448 * 448, 80
BERT_LAYER = 17


def describer():
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    m = Qwen2VLForConditionalGeneration.from_pretrained("Qwen/Qwen2-VL-7B-Instruct", quantization_config=q,
                                                        attn_implementation="sdpa", device_map="cuda").eval()
    proc = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-7B-Instruct", max_pixels=MAX_PIXELS, use_fast=True)
    proc.tokenizer.padding_side = "left"
    return m, proc


@torch.no_grad()
def caption(m, proc, paths, batch=4):
    from qwen_vl_utils import process_vision_info
    out = []
    for i in range(0, len(paths), batch):
        msgs = [[{"role": "user", "content": [{"type": "image", "image": str(p), "max_pixels": MAX_PIXELS},
                                              {"type": "text", "text": PROMPT}]}] for p in paths[i:i + batch]]
        texts = [proc.apply_chat_template(x, tokenize=False, add_generation_prompt=True) for x in msgs]
        imgs, _ = process_vision_info(msgs)
        inp = proc(text=texts, images=imgs, padding=True, return_tensors="pt").to("cuda")
        gen = m.generate(**inp, max_new_tokens=MAX_NEW, do_sample=False)
        out += [t.strip() for t in proc.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)]
    return out


def words(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).split()


def rouge_l(cand, ref):
    a, b = words(cand), words(ref)
    if not a or not b:
        return 0.0
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            dp[i + 1][j + 1] = dp[i][j] + 1 if x == y else max(dp[i][j + 1], dp[i + 1][j])
    lcs = dp[-1][-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(a), lcs / len(b)
    return 2 * p * r / (p + r)


class BertScore:
    def __init__(self):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained("roberta-large")
        self.model = AutoModel.from_pretrained("roberta-large", output_hidden_states=True).eval().to("cuda")

    @torch.no_grad()
    def emb(self, s):
        t = self.tok(s, return_tensors="pt", truncation=True, max_length=510).to("cuda")
        h = self.model(**t).hidden_states[BERT_LAYER][0, 1:-1]          # drop <s> and </s>
        return torch.nn.functional.normalize(h.float(), dim=1)

    def f1(self, cand, ref):
        a, b = self.emb(cand), self.emb(ref)
        sim = a @ b.T
        p, r = sim.max(1).values.mean().item(), sim.max(0).values.mean().item()
        return 2 * p * r / (p + r)


def main(folder, draw0=False, limit=None):
    dst = RUNS / f"{folder}_captions"
    dst.mkdir(exist_ok=True)
    todo = [p for p in load_table() if (RUNS / folder / p["key"] / "meta.json").exists()][:limit]
    m, proc = describer()
    t0, done = time.time(), 0
    for p in todo:
        key, src = p["key"], RUNS / folder / p["key"]
        f = dst / f"{key}.json"
        if f.exists():
            continue
        meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
        names = ["ref.png"] + [n for n, r in meta["releases"].items() if not draw0 or r["draw"] == 0]
        caps = caption(m, proc, [original(key)] + [src / n for n in names])
        f.write_text(json.dumps(dict(zip(["original.png"] + names, caps)), indent=1), encoding="utf-8")
        done += 1
        print(f"captions {key} {len(caps)} images, {(time.time() - t0) / done:.0f} s per photo", flush=True)
    del m
    torch.cuda.empty_cache()
    bs = BertScore()
    for p in todo:
        f, g = dst / f"{p['key']}.json", dst / f"{p['key']}_scores.json"
        if not f.exists() or g.exists():
            continue
        caps = json.loads(f.read_text(encoding="utf-8"))
        ref = caps["original.png"]
        g.write_text(json.dumps({n: dict(bertscore_f1=bs.f1(c, ref), rougeL_f1=rouge_l(c, ref))
                                 for n, c in caps.items() if n != "original.png"}), encoding="utf-8")
    print("== done", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    variant = a[a.index("--corpus") + 1] if "--corpus" in a else "loc200"
    main("protect_a" if variant == "all" else f"protect_a_{variant}", "--draw0" in a,
         int(a[a.index("--limit") + 1]) if "--limit" in a else None)
