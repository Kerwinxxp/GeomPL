# GPS as the generation condition: pilot (2026-10-04)

Question: can a fake location Z (GPS) condition the regeneration directly, replacing per-Z reference
photographs?  Code here; data, images and scores in `D:/GeoBayes_runs/gps_control_pilot_20261004`.
Delete both folders to remove the experiment.

## The published model is not usable as is

"GPS as a Control Signal for Image Generation" (Feng et al., CVPR 2025): Stable Diffusion 1.4 fine-tuned
at 512 px with a GPS embedding appended to the text tokens, **one model per city** (Manhattan 501,592
and Paris 315,306 Flickr photos), GPS normalised per city, generation only (no inpainting).
The repository https://github.com/cfeng16/GPS2Pix lists dataset, training and inference code as
"to be released" and provides no checkpoints.

## Local equivalent (no downloads)

SD1.5 inpainting + IP-Adapter (ViT-H).  The image-embedding condition is computed from Z and the
public YFCC4k corpus (4,368 geotagged photos, disjoint from the dev images):

| arm | condition |
|---|---|
| none | no location condition |
| text_city | city name in the prompt |
| gps_knn | mean IP-Adapter embedding of the 16 corpus photos nearest to Z |
| geoclip_soft | GeoCLIP-similarity-weighted mean over the 16 most Z-like corpus photos |
| geoclip_map | ridge map from the GeoCLIP location embedding of Z (held-out cosine 0.58 vs 0.53 for the global mean) |

Attackers over the frozen 150-location support: GeoRanker (fast scorer) and StreetCLIP are
independent; GeoCLIP built two arms, so its numbers are optimistic for them.

## Results

**Stage 1, full frame (12 targets x 2 seeds).** The condition carries location strongly.
GeoRanker: median log-prob gain over the null arm +3.2 to +3.5 nats for the three embedding arms,
+5.2 for text; Z median rank 7 to 10 of 150 (null: 98); Z in the top 10 for 62-71% (text 88%).

**Stage 2, the two dev images (regions 6.9% and 1.9% of the frame), silhouette and box regions,
3 seeds.** The regeneration is clean: no gray blocks, no collage, the box mode lets the model
choose the shape and complete the background.  But no method moves the whole-image attackers:
target probabilities stay at the level of B for every arm, including the previous FLUX
reference outputs re-scored with the same scorers.  For the Palenque image the true location keeps
65-81% GeoRanker probability whatever fills the region: B already gives it away.

**Stage 3, regions that carry the evidence (first 12 of the 42 images confirmed in Experiment C;
region median 16% of the frame), 2 fake targets per image, 2 seeds.**
Regeneration removes true-location evidence (GeoRanker log-prob drop about 2.0-2.7 nats, similar
to erasure at 1.8) but plants almost no evidence for Z: median gain over the null re-render
-0.07 to +0.09 nats (GeoRanker), +0.30 to +0.40 (StreetCLIP); Z median rank 65-76.
**Stage 3b** (same images; cue category in the prompt, IP-Adapter scale 1.0) gives more sensible
content but the same picture: GeoRanker gain -0.05 to +0.07 nats, StreetCLIP +0.05 to +0.10.

## Reading

The bottleneck is not the conditioning signal (stage 1) nor the inpainting quality (stage 2),
but locality: a whole-image attacker does not accept location evidence planted in a minority
region when the rest of the scene is consistent with another place.  Local regeneration
reliably removes true evidence; it does not plant fake evidence at these region sizes.
Consequences for the design are discussed in the session reply (2026-10-04).

Limits: SD1.5/IP-Adapter at 512 px; 2 dev images and 12 Experiment-C images; two or three seeds;
dev images have been viewed repeatedly; GeoCLIP is not an independent judge for its own arms.

## Files

`common.py` paths · `embed.py`, `loc_embed.py` corpus/location embeddings · `condition.py` arm vectors ·
`render.py` stage 1 · `render_stage2.py` · `render_stage3.py`, `render_stage3b.py` ·
`score.py --model georanker|streetclip|geoclip --stage <dir>` · `analyze_stage1.py`,
`analyze_stage2.py`, `analyze_stage3.py [stage3|stage3b]`.  Overview sheets:
`D:/GeoBayes_runs/gps_control_pilot_20261004/stage{1,2,3,3b}_overview.png`.
