"""SD 1.5 inpainting helpers.  The main line uses `work_size` and `protected_region`; the rest is the earlier
text-conditioned renderer these helpers come from.

Render a protected region "as at city c'" with SD1.5 inpainting (renderer v1: text-conditioned).

Privacy constraint (so that the release is post-processing of L' = c'):
the pixels inside the protected region are replaced by flat gray BEFORE the image reaches
the pipeline, and the pipeline runs at strength 1.0 (pure-noise latents), so the original
region content never enters the renderer. Only c' (via its name + descriptor) and the
already-public exterior are used. Outside the protected region, output pixels equal the input.

Protected region = category mask dilated by ~0.6% of the image diagonal, so object edges are
covered too. The same region is used for every c', for the eps=0 reference and for "erase".
Requires runtime.activate("georanker") (torch + diffusers).
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DESCRIPTORS = json.loads((HERE / "descriptors.json").read_text(encoding="utf-8"))
DESC_KEY = {"environment": "environment", "architecture": "architecture", "commercial/cultural": "commercial"}
SUBJECT = {"environment": "natural landscape and ground",
           "architecture": "buildings",
           "commercial/cultural": "street shops, goods and people",
           "all": "ordinary background consistent with the surrounding scene"}   # diagnostics only
NEGATIVE = ("text, letters, words, watermark, logo, blurry, lowres, cartoon, painting, drawing, "
            "frame, border, distorted, deformed")
GRAY = 127


def protected_region(mask):
    """Dilate a bool mask by ~0.6% of the diagonal (at least 3 px), square kernel."""
    from PIL import ImageFilter
    H, W = mask.shape
    r = max(3, int(round(0.006 * np.hypot(H, W))))
    m = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(2 * r + 1))
    return np.asarray(m) > 127


def prompt_for(category, city):
    """city=None -> location-free prompt (the 'erase' baseline)."""
    if city is None:
        return f"{SUBJECT[category]}, realistic photograph, natural lighting"
    desc = DESCRIPTORS[city][DESC_KEY[category]]
    return f"{desc}, {SUBJECT[category]} photographed in {city}, realistic photograph, natural lighting"


# v2 cue categories -> descriptor key used for the city-conditioned prompt
V2_DESC = {"vegetation": "environment", "terrain/water": "environment", "sky/weather": "environment",
           "road/infrastructure": "environment", "architecture": "architecture",
           "landmarks/buildings": "architecture"}          # everything else -> "commercial"


def prompt_mixed(keys, city):
    """keys: descriptor keys ordered by their area share in the region (at most two are used)."""
    if city is None:
        return "ordinary scene content consistent with the surroundings, realistic photograph, natural lighting"
    desc = "; ".join(DESCRIPTORS[city][k] for k in keys[:2])
    return f"{desc}, photographed in {city}, realistic photograph, natural lighting"


def crop_box(region, min_side=384, margin=0.25):
    H, W = region.shape
    ys, xs = np.nonzero(region)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    h, w = y1 - y0, x1 - x0
    y0 -= int(margin * h); y1 += int(margin * h); x0 -= int(margin * w); x1 += int(margin * w)

    def widen(a, b, need, limit):
        if b - a < need:
            extra = need - (b - a)
            a -= extra // 2; b += extra - extra // 2
        if a < 0:
            b -= a; a = 0
        if b > limit:
            a -= b - limit; b = limit
        return max(a, 0), min(b, limit)

    y0, y1 = widen(y0, y1, min(min_side, H), H)
    x0, x1 = widen(x0, x1, min(min_side, W), W)
    return int(x0), int(y0), int(x1), int(y1)


def work_size(w, h, short=512, long_cap=768):
    s = short / min(w, h)
    if max(w, h) * s > long_cap:
        s = long_cap / max(w, h)
    return max(64, int(round(w * s / 8)) * 8), max(64, int(round(h * s / 8)) * 8)


class Renderer:
    def __init__(self, steps=25, guidance=7.5):
        import torch
        from diffusers import StableDiffusionInpaintPipeline
        from runtime import SD_INPAINT
        self.torch = torch
        self.pipe = StableDiffusionInpaintPipeline.from_pretrained(
            str(SD_INPAINT), dtype=torch.float16, variant="fp16", safety_checker=None,
            requires_safety_checker=False).to("cuda")
        self.pipe.set_progress_bar_config(disable=True)
        self.steps, self.guidance = steps, guidance

    def render(self, image, region, category, city, seed, prompt=None):
        """image: PIL RGB; region: bool (H, W) protected region; city: cluster label or None.
        prompt overrides the category prompt (mixed-category regions, see prompt_mixed)."""
        src = np.asarray(image.convert("RGB")).copy()
        src[region] = GRAY                                   # original region never reaches the model
        x0, y0, x1, y1 = crop_box(region)
        crop = Image.fromarray(src[y0:y1, x0:x1])
        cmask = Image.fromarray((region[y0:y1, x0:x1] * 255).astype(np.uint8))
        ww, wh = work_size(x1 - x0, y1 - y0)
        g = self.torch.Generator("cuda").manual_seed(int(seed))
        out = self.pipe(prompt=prompt or prompt_for(category, city), negative_prompt=NEGATIVE,
                        image=crop.resize((ww, wh), Image.LANCZOS),
                        mask_image=cmask.resize((ww, wh), Image.NEAREST),
                        width=ww, height=wh, strength=1.0,
                        num_inference_steps=self.steps, guidance_scale=self.guidance,
                        generator=g).images[0]
        out = np.asarray(out.resize((x1 - x0, y1 - y0), Image.LANCZOS))
        res = np.asarray(image.convert("RGB")).copy()
        sub = region[y0:y1, x0:x1]
        res[y0:y1, x0:x1][sub] = out[sub]
        return Image.fromarray(res)
