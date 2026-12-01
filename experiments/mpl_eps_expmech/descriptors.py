"""Per-city visual descriptors used in the rendering prompts (one GPT-4o text call per city).

A descriptor depends only on the candidate city c' (public knowledge), never on the image,
so rendering from it stays post-processing of the mechanism output L' = c'.
Output: descriptors.json {cluster label: {environment, architecture, commercial}}.
Run: python experiments/mpl_eps_expmech/descriptors.py   (needs OPENAI_API_KEY; cached)
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runtime import ROOT, RUNS  # noqa: E402

sys.path.insert(0, str(ROOT))
import data  # noqa: E402

OUT = HERE / "descriptors.json"
PROMPT = """You help render photographs that look as if they were taken in a given place.
Place: "{label}" (latitude {lat:.4f}, longitude {lon:.4f}).
The name can be ambiguous or refer to an overseas territory: the COORDINATES decide which
place is meant. Describe the place at those coordinates.

Write three short visual descriptions (8-20 words each), usable as Stable Diffusion prompts,
describing what is TYPICAL of this place:
- "environment": vegetation, terrain, climate, sky, water and ground typical of this place
- "architecture": typical building style, materials, roofs, windows and colours
- "commercial": typical shopfronts, market stalls, goods, clothing and street signage style
  (you may name the script or language of signs; no brand names)

Do not name famous landmarks. Reply with ONLY a JSON object with the keys
"environment", "architecture", "commercial"."""


def main():
    from cue_extract.mllm import MLLMClient
    client = MLLMClient(model="gpt-4o", cache_dir=str(RUNS / ".mllm_cache"), temperature=0.0)
    g = data.geometry()
    out = {}
    for label, (lat, lon) in zip(g["clusters"], g["coords"]):
        msg = [{"role": "user", "content": PROMPT.format(label=label, lat=lat, lon=lon)}]
        r = client._chat_json(msg)
        missing = {"environment", "architecture", "commercial"} - set(r)
        if missing:
            raise ValueError(f"{label}: missing {missing}")
        out[label] = {k: str(r[k]).strip() for k in ("environment", "architecture", "commercial")}
        print(label, "|", out[label]["environment"][:70], flush=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT, len(out))


if __name__ == "__main__":
    main()
