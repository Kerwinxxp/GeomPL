# GeoCLIP attacker substitution

Approved scope: repeat the completed im2gps3k effective200 seed-0 experiment,
changing only the attacker. Exponential draw 1 and draw 2 remain paused.

## Frozen experiment

- 200 identical images, extracted cues and protected union masks.
- Reuse source PNG bytes, without regeneration: original; Laplace limit and
  epsilon 2/4/6/8/10; finite-RGB exponential uniform limit and epsilon 2/4/6/8/10.
  Total: 2,600 scored images, draw 0 only.
- Same ordered gallery: 132 labels, 131 locations after the existing 2 km merge,
  and 8,515 unordered location pairs. No default model gallery or top-k truncation.
- Both shared reference rasters are preserved. All references and scored images
  receive NEW GeoCLIP beliefs. No GeoRanker probabilities enter GeoCLIP mPL.
- Reuse the existing pair-mean / pair-maximum mPL implementation, units
  nats / 1,000 km, budgets B=0.1..0.5, strict exceedance rule, image-level bootstrap.

## Changed instrument

Use the locally cached pretrained GeoCLIP model, without training, fine-tuning,
temperature fitting or a new dataset. Retain its learned logit scale, with an
additional softmax temperature of 1. Report its model and preprocessing hashes.
Different model confidence scales do not establish a ranking of attacker strength.
Compare trends and reductions within each attacker as well as raw measurements.

Preserve GeoRanker's external image preparation: PIL BICUBIC resize to the
frozen score_size, convert to RGB, JPEG encode at quality 90, then decode. GeoCLIP's
native 224-pixel CLIP resize / center crop / normalization is part of the new
attacker, recorded explicitly. The internal tensors cannot be identical across
architectures. Audit how much protected mask survives the native center crop.

Cache GPS features once and batch image encoding. Validate the optimized logits
against the official normalized image/GPS dot-product formula, singleton versus
batch scoring, positive normalized full-support beliefs, and exact input hashes.
Start with the fixed statue / tram / stone-column technical pilot, then complete
the full preselected cohort regardless of pilot trend. Never select images or
tune temperature based on mPL reduction.

## Interpretation

This evaluates empirical attacker-dependent belief shift. It does not prove
that city-level mPL is bounded by pixel-domain mechanism epsilon. A reference
image compared with itself has zero mPL by construction. Report both reference
choices and both metrics even if the direction or mechanism ordering differs
from GeoRanker. One draw does not assess noise-seed uncertainty.
