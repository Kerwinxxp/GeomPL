# Multiscale cue leakage by marginalised removal: 20-image real-data pilot (2026-10-05)

Question: how much location evidence does each cue region of a real photo carry, and at which
spatial scale?  Code here; renders, masks and scores in `D:/GeoBayes_runs/cue_scale_pilot_20261005`.
Delete both folders to remove the experiment.  Full tables: `ANALYSIS.md`.

## Design

- 20 im2gps3k photos (`data/subset200_hires.jsonl`), outcome-blind SHA256 order, each with 3
  non-overlapping SAM3 cue regions (1-35% of the frame each, largest first): 60 cues.
- Candidates per photo: true location s, 8 ring points at 1, 3, 10, 30, 100, 300, 1000, 3000 km,
  plus the 150 global locations (~215 points).
- Removal: SD1.5 inpainting with a location-free prompt, pasted back inside the region only;
  the attacker's beliefs are averaged over K inpaintings (marginalisation).  Singles K=8 (two
  K=4 halves for test-retest), pairs / all / nulls K=4; gray fill for every state.
- Null: the same region shape translated onto non-cue content (equal area).
- Attackers: GeoCLIP (coordinates natively) and GeoRanker with the GPS-only prompt; temperatures
  by NLL on 100 YFCC4k photos.
- Fields: in-context (Y vs Y-k), isolated (only k kept vs nothing kept), 3-player Shapley.
  Profile P(r) = field(s) - mean field(ring r), nats; lambda(r) = mPL over pairs with d >= r.

## Results

**Attacker resolution (100 YFCC photos, truth vs ring points).** GeoCLIP prefers the truth over points
1 / 10 / 100 km away in 73 / 83 / 91% of photos; a shuffled-image control gives 54 / 56 / 59%, so the
fine resolution is image evidence, not a location prior.  GeoRanker (GPS-only prompt) is at chance up
to 10 km (49-54%), 60-64% at 30-100 km, informative only from 300 km (70-93%).

**Criterion 1, cue evidence above the null.** GeoCLIP: lambda(r) in-context about 2x null at every
r (80-90% of cues above their own null, Wilcoxon p <= 2e-6); unsigned |P(r)| 0.15-0.36 nats vs
0.06-0.13 for the null (p <= 0.001 at every r, including 1-10 km).  GeoRanker: above null too,
but below 100 km the absolute effects are ~0.01-0.02 nats (its lambda at small r is a tiny
difference divided by a small distance).  **Met for GeoCLIP at all scales; for GeoRanker only >= 300 km.**

**Criterion 2, marginalisation stabilises cue rankings.** Two independent removals per cue:

| | GeoCLIP single / K=4 | GeoRanker single / K=4 |
|---|---|---|
| same top cue in image | 54% / 80% | 44% / 60% |
| within-image Spearman | 0.49 / 0.80 | 0.29 / 0.60 |
| test-retest r (60 cues) | 0.83 / 0.96 | 0.67 / 0.89 |

**Met.**  A single inpainting picks a different top cue in about half the images.

**Criterion 3, distinct scale shapes consistent across attackers.** Within GeoCLIP, environment
cues grow with scale (median P +0.30 at 100 km, +1.16 at 3000 km), while landmark/architecture
cues sit at 10-30 km and stay flat.  But over cues, fine and coarse evidence correlate at 0.72, so
magnitude dominates shape.  Agreement between the attackers per cue: Spearman 0.29-0.40 at
>= 300 km, ~0 below 100 km, where GeoRanker is blind.  **Not met**: with GeoRanker unable to
resolve fine scales there is no second fine-scale attacker, and the category groups are small (n = 1-17).

**Other findings.**
- Gray fill is not a valid removal: its equal-area null is as large as the cue itself (GeoCLIP
  P(3000 km) gray null +0.60 vs gray cue +0.54; inpainting null +0.02).
- Signed fields matter: some cues push belief away from the truth at fine scale (French sign
  -0.82 nats at <= 30 km; "Transamerica-like" building -0.58), invisible to an unsigned max.
- Isolated > in-context for 62% of cues at 1000 km (GeoCLIP, median +0.13 nats): part of a cue's
  evidence is also carried by the rest of the image (redundancy).
- Strongest cues: an ocean shoreline (+2.5 nats at <= 30 km, +6.0 at >= 300 km); most single cues
  are 0.1-0.4 nats.

## GeoCLIP-only run on 48 images (144 cues)

Decision 2026-10-05: GeoCLIP is the single attacker.  All 48 of the 200 SAM3-annotated photos with 3
usable cues (first 20 = pilot).  Tables: `ANALYSIS.md` (pilot tables in `ANALYSIS_pilot20.md`).

| check | pilot 20 images | new 28 images (unseen) |
|---|---|---|
| unsigned evidence vs null, 10 km | 0.15 vs 0.06 nats, p = 1e-4 | 0.24 vs 0.10, p = 3e-7 |
| unsigned evidence vs null, 1000 km | 0.29 vs 0.13, p = 4e-4 | 0.54 vs 0.17, p = 1e-8 |
| cues with mPL above own null | 87% | 82% |
| test-retest r, single / K=4 | 0.83 / 0.96 | 0.74 / 0.90 |

- All 144 cues: evidence above null at every scale 1-3000 km (unsigned p <= 1e-8; mPL 81-88% of
  cues above null, p <= 1e-14).  K=4 marginal: same top cue 83% vs 62% for a single inpainting.
- Scale shape: environment cues put a smaller share of their evidence at <= 30 km than
  landmark / architecture / text cues (median 0.45 vs 0.66, Mann-Whitney p = 0.0025); across all
  categories Kruskal-Wallis p = 0.07.  Fine and coarse evidence still correlate (r = 0.71).
- Signed: 27 of 144 cues lower the true location against points <= 30 km away (P < -0.1 nats).
- Share of the photo's evidence: removing all three cues (median 31% of the frame) removes a median
  14-30% of the photo's log-odds of truth vs ring (10-3000 km; e.g. 1.89 of 8.39 nats at 1000 km);
  for r >= 100 km removing all three removes more than the sum of the three single removals.
- Redundancy: at 1000 km the isolated cue carries more than its in-context contribution for 69% of
  cues (median 0.58 vs 0.22 nats, p = 6e-8).

## Reframed metrics (items 1-4, `analyze_v2.py` -> `ANALYSIS_v2.md`)

Defined before looking at the values; 95% CIs bootstrap over photos.
1. Evidence per area, cue vs its equal-area null: 2.0-2.8x (ratio of means; CI lower bound >= 1.57
   at every scale).
2. Null-corrected mPL (lambda_cue - lambda_null) > 0 for 81-88% of cues at every scale.
3. 4-player Shapley {cue 0, cue 1, cue 2, rest}: the three cues (median 31% of the frame) carry 54-57%
   of the photo's evidence at 1-100 km, 50% at 1000 km, 46% at 3000 km; evidence per unit area is
   2.4-2.8x the rest at <= 100 km, 1.8x at 3000 km.  In-context removal of all three cues gave only
   14-30%: the difference is evidence the cues share with the rest of the photo, which Shapley splits
   between them (efficiency axiom) and removal attributes to neither.
4. Direction, against the 95th percentile of null noise: cues point at the truth in 12-19% of cases
   per scale; misdirection 7-9% at <= 30 km (null false-positive rate ~3% per side), 1-2% at >= 300 km.
   Misdirection exists at fine scale but is a minority effect.

## Item 5: whole-photo partition (`partition.py`, `render_partition.py`, `analyze_partition.py`)

12 colour/position superpixels per photo (independent of the cue choice), KernelSHAP with 24 paired
coalition pairs x K = 2 inpaintings; empty coalition = state x012.  Tables: `ANALYSIS_partition.md`;
figure `figures/fig14_partition`.
- Concentration (cross-fitted, so estimator noise cannot create it): the densest 25% of the area holds
  39-47% of the photo's evidence (uniform = 25%; CI above 25% at 3, 30-3000 km).
- Alignment with the SAM3 cue regions: segment evidence density inside vs outside cue regions
  1.23-1.43x (CI lower bound 1.01-1.05 at >= 100 km, includes 1 at <= 30 km); per-photo Spearman
  0.09-0.15.  Weaker than the 4-player result (2.4-2.8x) because segments straddle cue borders and
  the estimates are noisy, both of which pull the ratio toward 1.
- Split-half reliability of single segment values is low (0.12-0.26): aggregate results are usable,
  single-photo maps are not.  More coalitions or fewer segments would be needed for per-photo maps.

## Gap filling: attacker decides which regions are sensitive (2026-10-10/11)

Question: the LLM proposes the cues but GeoCLIP is the attacker; which proposals does the attacker
use, and what does it use that the LLM did not propose?  `gapfill_blocks.py` splits the rest of each
photo into 4 colour/position blocks, `render_gapfill.py` renders the 112 new coalitions of the
7-player game {3 LLM cues, 4 blocks} (K = 4; 448 renders per photo, 12 min, 9.8 h for 48 photos),
`analyze_gapfill.py` -> `ANALYSIS_gapfill.md`, `plot_gapfill.py` -> `figures/fig_gapfill`.
Filter fixed in advance: a region is sensitive if its evidence density exceeds the photo's average;
selection and measurement on disjoint seed halves.  Ranges are over the 8 scales.

- Measurement is reliable at this granularity: split-half correlation 0.95 for cues, 0.89-0.92 for
  blocks (12-segment KernelSHAP: 0.12-0.26).
- Over-proposed: 56-62% of LLM cues pass, so about 40% are no denser than the photo's average.
  Missed: 31-36% of rest blocks pass.  At 30 km, 5 of 48 photos have no passing cue and in 13 of 48
  the densest region is a rest block.
- LLM cues: 43-49% of the evidence on 33% of the area.  Filtered set (cues and blocks that pass):
  63-70% on 37-41%.  LLM cues that pass alone: 37-41% on 16-19%.
- Same area as the LLM cues, regions ranked by the attacker: 53-58% against 43-49%, +8 to +11 points
  (CI lower bound +5 or more at every scale); chance 33%.
- The cue share is 44-49% here against 50-57% in the 4-player game: the Shapley value is not
  invariant to splitting the rest into several players, so shares are comparable only within a game.

Second level (2026-10-11): the 59 rest blocks that pass at 5 or more of the 8 scales (36 photos) are
split in two (`gapfill_refine.py`); the split of the block's value between the halves is an Owen
value estimated on 20 sampled contexts, K = 4 (`render_gapfill2.py`, 160 renders = 4.4 min per block,
4.2 h; `analyze_gapfill2.py` -> `ANALYSIS_gapfill2.md`, `plot_gapfill2.py` -> `figures/fig_gapfill2`).

- The split is measured reliably (seed halves 0.89-0.94; disjoint context samples 0.67-0.85).
- Evidence inside a passing block is only mildly concentrated: the denser half holds 63-72% of the
  block's evidence on 48-55% of its area.
- Filtered set after refinement: area down 2-4 points (CI excludes 0), coverage unchanged (-2 to +1
  points): 62-70% of the evidence on 34-38% of the area.
- Same area as the LLM cues: 55-60% after refinement, +1 to +3 points over the 7 players and +10 to
  +13 points over the LLM cues.
- Reading: returns diminish quickly; four rest blocks are about the useful granularity for this
  attacker, and splitting passing blocks cannot raise coverage (that would need the failing blocks).

Closing the loop (`analyze_gapfill_removal.py` -> `ANALYSIS_gapfill_removal.md`, existing renders only):
actually removing the selected regions leaves the attacker most of its evidence.  Removing all LLM
cues (33% of the area) leaves 74-91%; removing the filtered set (37-41%) leaves 55-73%, 12-19 points
less (CI excludes 0).  The Shapley share (63-70%) is therefore not the share removed by deleting the
set: the remaining regions are redundant with it.  A set defined by Shapley density is consistent
with the attacker by construction but is not a sufficient protection set.

## Limits

20 photos, 60 cues, one run; categories small; some nulls overlap other content (median overlap low,
max 0.78); GeoRanker GPS-only prompt may be weaker than its labelled variant; SD1.5 refills
context-implied content (e.g. a removed skyline comes back as a skyline), so in-context values are
conditional on the rest of the image by design; the photos have been viewed in earlier work.

## Files

`common.py` paths, candidates · `select_cases.py` images, regions, nulls, calibration set ·
`render_removals.py` · `score.py --model georanker|geoclip --set pilot|calib` · `analyze.py` ->
`ANALYSIS.md`, `RUNS/analysis.json` · `chain.sh`, `chain_geoclip.sh` · `resolution.py` (GeoCLIP
resolution with the shuffled-image control) · `plot_results.py` -> `figures/fig1..fig9` (.png, .pdf).
