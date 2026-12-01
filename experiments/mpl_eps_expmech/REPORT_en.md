# The mPL–ε relationship: moving the protection mechanism into location space

GeoBayes project · 2026-09-26 · code and results: `experiments/mpl_eps_expmech/`

## 0. Summary

- **Problem.** The leakage metric mPL is normalised by the geographic distance between cities, while the earlier pixel-noise mechanism defined ε on a pixel distance. The two units differ, so "how mPL varies with ε" could not be compared. Pixel distance also cannot be converted into geographic distance: neighbouring cities can have completely different signs and licence plates.
- **Method.** Define the mechanism directly on location: an exponential mechanism over the 137 candidate cities samples a fake location L′ (ε in nats / 1000 km, the same unit as mPL), and the sensitive region of the image is re-rendered "as it would look at L′". Following the standard differential-privacy assumption, the attacker **knows the mechanism**: it uses a geolocation model's output as a likelihood and converts it into a posterior over the true location through the mechanism. The mPL formula itself is unchanged. mPL is then 0 at ε → 0 and ≤ ε throughout, so it can be compared with ε directly.
- **Main result.** On 42 real photographs whose location information is concentrated in a few regions, mPL rises monotonically with ε (42/42), follows the bound mPL = ε closely at small ε, then saturates. Median knee ε*: 1.45 for GeoRanker, 5.8 for StreetCLIP (fake-location displacement of roughly 1500 km and 300 km); the plateau is 76% / 63% of the mPL the attacker obtains from the original image, the gap being information the re-render does not bring back.
- **Findings along the way.** The regions produced by the original cue extraction hardly reduce the attacker's evidence when masked (no better than random blocks of equal area). After redoing the extraction, location information turns out to be spread over the whole scene: only about 27% of the photographs allow ≤ 30% of the frame to remove more than half of the evidence. The main result holds for that subset only.
- **Limitations.** One renderer (SD1.5, which cannot draw text or small objects), two attackers, 42 images; mPL is unsigned, so the plateau reflects how concentrated the posterior is, not whether it is correct.

## 1. Problem

The paper's storyline is: extract localisable cues from a photograph → measure with mPL how much each cue changes the attacker's belief → protect the cue regions with a privacy parameter ε → measure the protection with the same metric. mPL is defined as

mPL(a, b) = |log posterior-odds(a : b) − log prior-odds(a : b)| / d(a, b)

averaged (mean-pair) or maximised (max-pair) over candidate city pairs (a, b), with d the great-circle distance in thousands of km. Its theoretical property: if the mechanism satisfies ε·d-metric DP, then mPL ≤ ε for a Bayesian attacker.

The earlier protection added Laplace noise to region pixels, with ε defined on the pixels' L1 distance. Pulled back to city space, pixel distance has no bound: the appearance difference of a region does not vanish as d(a, b) → 0, so a pixel mechanism yields no city-level ε and the "mPL–ε curve" has no comparable x-axis. The only remedy is a mechanism acting on a space aligned with geographic distance.

## 2. Method

### 2.1 Mechanism: exponential mechanism on locations + re-rendering at the fake location

The secret is the city L, drawn from the candidate set C (137 cities). The mechanism has two steps:

1. Sample a fake location: P(L′ = c′ | L) ∝ exp(−ε · d(L, c′) / 2). The factor 2 accounts for the normalising constant varying with L; the mechanism then satisfies ε·d-mDP exactly.
2. Re-render: the protected region is inpainted with Stable Diffusion 1.5 "as it would look at L′". The prompt is built from per-city descriptions written in advance by GPT-4o (vegetation/terrain, architecture, street commerce) and depends only on L′. The region's original pixels are filled gray before rendering, so the renderer never sees them; the released image is post-processing of the mechanism output L′ and the meaning of ε is preserved.

The exponential mechanism was chosen over planar Laplace because the fake location always lies in the candidate set: the attacker's candidate set, the denominator of mPL and the mechanism's distance are the same cities and the same d. A practical benefit of a finite candidate set: each image is rendered and scored once per city, after which the curve at any ε is an exact re-weighting — no Monte Carlo.

![Fig. 1. Transition distribution W_ε(L′ | L) of the exponential mechanism over the 137 candidate cities, true city Paris. Bubble area = probability. At ε = 0.2 the fake location is nearly uniform over the globe (mean displacement 3748 km); at ε = 50 it is Paris itself with probability 0.32 and the mean displacement is 9 km.](results/fig_mech_map.png)

![Fig. 2. Mechanism strength vs ε (median over the 137 true-city choices): left, expected distance from the fake to the true location; right, probability that the fake location equals the true one. ε ≈ 1 corresponds to about 2000 km, ε ≈ 10 to about 130 km.](results/fig_mech_stats.png)

![Fig. 3. One image released at several ε, one random draw of L′ each (true city Paris; the protected region, windows and buildings, is outlined in red). ε = 0.2 drew a Swiss mountain village, ε = 1 happened to draw Paris, ε = 5 drew Seraing in Belgium, ε = 50 drew Saint-Ouen 6 km away. The region is redrawn as the drawn place would look; the rest of the frame is unchanged.](results/fig_mech_release.png)

### 2.2 Attacker and the computation of mPL

A geolocation model (GeoRanker; StreetCLIP as a second attacker) maps a released image I to a distribution q_I(c″) over the 137 cities: "this image looks as if taken at c″". Two ways to use it:

- **At face value**: take q_I as the attacker's posterior. The resulting mPL does not depend on ε (Section 5): at every ε the mechanism releases a clear, confident image, which at small ε merely points at a random city; mPL takes an absolute value and cannot tell a belief pushed towards the true city from one pushed towards a random city.
- **Mechanism-aware (the main quantity of this report)**: the attacker knows that the release was rendered at L′ and that L′ was drawn from L through W_ε, hence

  P(L = a | I) ∝ prior(a) · Σ_c″ W_ε(c″ | a) · q_I(c″)

  which is then inserted into the original mPL formula. This is exactly the attacker of the mPL ≤ ε theorem. One checks that at ε = 0 the posterior equals the prior and mPL = 0; at ε → ∞ the posterior equals q_I; and for every ε and every city pair |Δ log-odds| ≤ ε · d holds exactly (because W_ε(c″|a) ≤ e^{ε d(a,b)} W_ε(c″|b) for each c″). All three are unit-tested.

Per image, mPL is the expectation over the release: Σ_c′ W_ε(c′ | L) · mPL(image rendered at c′).

What the experiment measures is therefore not "whether mPL ≤ ε" (a theorem) but the **shape** of the curve: where it bends and how high it saturates. Both depend on the attacker and the renderer.

### 2.3 Data and pipeline

- **Candidate cities**: reverse-geocoding the ground truth of the 200-image Im2GPS3k subset gives 138 city labels, merged within 2 km into 137 points; median nearest-neighbour distance 132 km.
- **Cue extraction (v2)**: GPT-4o lists cues in a chain-of-thought format (following DoxBench), with a "scene substrate" checklist (vegetation, terrain and water, sky, road surface and infrastructure, ordinary buildings, vehicles, clothing, commerce, text); each cue is segmented by SAM3; the former 40% area cap is removed; two further rounds mine residual cues on the image with found regions masked. 1737 segmentable cues over 200 images. Section 5 explains why the extraction was redone.
- **Image selection (experiment C)**: only images whose location information is concentrated are kept — there exists a set of cues covering ≤ 30% of the frame whose graying reduces GeoRanker's evidence for the true city by ≥ 50%; this is confirmed once more with a location-free re-render instead of gray (drop ≥ 30%) to exclude false positives caused by the gray fill itself. Of 174 images with evidence, 47 are selected and 42 confirmed (27%). Their protected region has a median of 2 cues and 16% of the frame.
- **Rendering and scoring**: per image, one render per city (seed 0), two extra seeds for the 10 cities nearest the true one, two location-free "erase" renders and the original: 42 × 160 = 6720 images, each scored by GeoRanker and StreetCLIP. ε grid: 37 log-spaced points in 0.05–50.

## 3. Main result

![Fig. 4. Main result. Left: mean-pair mPL of the mechanism-aware attacker vs ε (median and interquartile band over 42 images), blue GeoRanker, orange StreetCLIP, gray line the bound mPL = ε. Right: each curve normalised by its plateau; dotted lines mark the knees.](results/fig_main_compare.png)

![Fig. 5. The same result on linear axes. Left: linear mPL, log ε; right: both linear (ε up to 12). Dotted lines: each attacker's mPL on the original image.](results/fig_main_compare_linear.png)

| ε | GeoRanker mean-pair median [IQR] | GeoRanker max-pair | StreetCLIP mean-pair median [IQR] | StreetCLIP max-pair | bound ε |
|---|---|---|---|---|---|
| 0.05 | 0.009 [0.005, 0.010] | 0.019 | 0.010 [0.008, 0.011] | 0.028 | 0.05 |
| 0.5 | 0.089 [0.053, 0.100] | 0.217 | 0.101 [0.084, 0.110] | 0.285 | 0.5 |
| 1.1 | 0.153 [0.091, 0.236] | 0.452 | 0.203 [0.178, 0.236] | 0.726 | 1.1 |
| 1.9 | 0.187 [0.108, 0.425] | 0.675 | 0.304 [0.246, 0.409] | 1.254 | 1.9 |
| 5 | 0.239 [0.143, 0.605] | 1.328 | 0.511 [0.418, 0.655] | 2.744 | 5 |
| 11 | 0.270 [0.153, 0.665] | 2.459 | 0.704 [0.547, 0.885] | 5.930 | 11 |
| 50 | 0.312 [0.164, 0.743] | 6.200 | 1.134 [0.877, 1.341] | 25.013 | 50 |

Headline numbers (nats / 1000 km):

| | GeoRanker | StreetCLIP |
|---|---|---|
| images with a monotone curve | 42/42 (Spearman 1.00) | 42/42 |
| knee ε* (half of the plateau) | 1.45 (IQR 1.00–1.81) | 5.77 (5.16–6.92) |
| plateau (mean-pair mPL at ε = 50) | 0.31 (0.16–0.74) | 1.13 (0.88–1.34) |
| plateau / mPL of the original image | 76% (original 0.56) | 63% (original 1.79) |
| mPL / ε at small ε | 0.18 | 0.20 |

Reading:

- **The shape is stable**: for both attackers the curve rises monotonically from 0, stays below the bound, sits at about 20% of the bound at small ε, and saturates. This part is guaranteed by the mechanism and holds for any likelihood model.
- **Knee and plateau depend on the attacker.** StreetCLIP's knee is 4× GeoRanker's because its judgement on an image is sharper (original-image mPL 1.79 vs 0.56), so a more concentrated mechanism distribution is needed before its posterior reaches the plateau. This agrees with the earlier synthetic experiment, where frozen CLIP-type models overestimated leakage 3–4×. The knee is best reported as a range (about 1.5–6, i.e. a mean fake-location displacement of roughly 300–1500 km).
- **The plateau is set by the renderer**: both plateaus reach only 63–76% of the original image; the gap is information SD1.5 does not draw back when rendering at the true city.

By type of protected cue (group = the category with the largest area inside the protected region; regions under 3% of the frame listed separately):

| cue group | n | region | GeoRanker ε* | GeoRanker plateau | plateau / original | p(true city): original → true-city render | StreetCLIP ε* | StreetCLIP plateau |
|---|---|---|---|---|---|---|---|---|
| all | 42 | 0.16 | 1.45 | 0.31 | 76% | 0.10 → 0.03 | 5.77 | 1.13 |
| nature (vegetation / terrain / water) | 14 | 0.20 | 1.52 | 0.48 | 81% | 0.09 → 0.04 | 5.76 | 1.24 |
| buildings / landmarks | 11 | 0.14 | 1.64 | 0.65 | 79% | 0.27 → 0.05 | 5.69 | 1.26 |
| road / vehicles | 3 | 0.11 | 1.09 | 0.29 | 91% | 0.09 → 0.02 | 7.94 | 1.34 |
| people / commerce | 3 | 0.24 | 0.89 | 0.15 | 73% | 0.07 → 0.02 | 4.98 | 0.84 |
| text / signs | 2 | 0.17 | 1.03 | 0.16 | 37% | 0.12 → 0.01 | 7.99 | 0.70 |
| small objects (< 3% of frame) | 5 | 0.01 | 1.68 | 0.25 | 73% | 0.34 → 0.04 | 5.37 | 1.06 |

**A point that must be stated: mPL is unsigned.** The column "p(true city)" shows that after re-rendering at the true city GeoRanker's median probability for the true city falls from 0.10 to 0.03 (buildings: 0.27 to 0.05). A sizeable part of the plateau therefore comes from a posterior that is sharp but peaked at another city — the re-render carries the attacker to a place that looks similar. In the semantics of mPL (and of differential privacy) this counts as a change of odds all the same, but it is not a recovery of the true location. Text and small objects show this most clearly: knee and plateau look ordinary, yet the probability of the true city is close to 0, because SD1.5 cannot draw text or tiny objects and the re-render amounts to erasure plus random substitution.

## 4. Examples

Each figure shows six panels and a curve: the original (protected region outlined in red), a location-free erase, the re-render at the true city, at the nearest city, at a city about 1500 km away, and at the farthest city; the curve is the attacker's evidence for the true city vs ε (a signed auxiliary quantity, not mPL). Under each panel: GeoRanker's probability for the true city and its top-1 guess.

![Fig. 6. Paris: only the windows and buildings at the street side are re-rendered. Rendered as Paris, the attacker's probability for Paris is 0.62, close to the original 0.67; rendered as Italy or Indonesia it is carried to Seville or Bali.](results/viz_c/468114689_6f7d634bae_220_7885919@N07_report.png)

![Fig. 7. Slovenian lakeshore: the forest and houses across the lake are re-rendered. Rendered as Poreč, Croatia (137 km), the attacker still guesses the Slovenian region; rendered as Turkey or Argentina the probability drops to 0.01–0.02.](results/viz_c/754881567_128bec18c6_1427_78247883@N00_report.png)

![Fig. 8. Istanbul: the protected region is a hand-written Turkish sign. SD1.5 cannot write text, so the sign is wiped out whatever the fake location; all releases look the same to the attacker and the mechanism degenerates to erasure for this cue type.](results/viz_c/149866866_e6a46a330b_52_63163416@N00_report.png)

![Fig. 9. Cuba: the protected region is a distant red vintage car covering 1% of the frame. On the original the attacker gives Cuba 0.84; every re-render leaves 0.01–0.03: the region is too small for the renderer to draw a "Cuban vintage car", and no ε brings it back.](results/viz_c/370662822_d4198634bb_157_13527886@N00_report.png)

## 5. How we got here

### 5.1 Protecting whole cue categories (E1) gave a weak signal

The first design protected the three most frequent cue categories (environment 32%, architecture 17%, commerce/clothing 14%) one at a time, 10 images each, with the attacker taking releases at face value. Result: the literal mPL did not depend on ε and stayed at the noise level of "same prompt, different seed" (about 0.09); only architecture showed a faint signal at ε ≈ 1–5.

![Fig. 10. The original mPL for a face-value attacker on the 42 images of experiment C: independent of ε, even slightly decreasing. This is the necessary consequence of using q_I as the posterior; compare with Fig. 4.](results/fig_c1_mpl_raw.png)

### 5.2 The cue extraction itself was the problem

We checked "how much evidence remains after graying all extracted cues" (evidence = the attacker's log-probability of the true city above that of an all-gray image):

| state (200 images, GeoRanker) | masked area | evidence retained | top-1 within 200 km |
|---|---|---|---|
| original | — | 100% | 62% |
| all cues of the original extraction grayed | 23% | 92% | 51% |
| all cues of extraction v2 grayed | 99% | 2% | 8% |

Masking the regions of the original extraction barely affects the attacker. The more direct test is a control with random blocks of equal area (Fig. 11): the original extraction's curve coincides with the random one. The original "cues" therefore did not carry the attacker's evidence any more than random regions — the root cause of the weak signal in 5.1. The DoxBench paper (Luo et al., ICLR 2026) reports the same phenomenon at the case level: after the main cue is masked, the model falls back on secondary cues and still succeeds.

![Fig. 11. Evidence retained vs masked area: extraction v2 (blue), original extraction (orange), random blocks of equal area (gray dashed); medians over 200 images. The original extraction is indistinguishable from random; v2 is more effective at every area, but about half of the frame must be masked to remove half of the evidence.](results/extract_v2_curve_all.png)

### 5.3 Location information is spread out; only some photographs suit region-level protection

With extraction v2 (Fig. 11, blue), masking 50% of the frame removes 43% of the evidence and 70% removes 69%; under the attacker-optimal masking order, the median area needed to halve the evidence is 28%, with a bimodal distribution: for about half of the images a few cues suffice, for the other half most of the frame must go. In everyday photographs, location information (climate, light, vegetation, road surface, ordinary buildings) fills the scene and is redundant; masking one part does not remove it.

The main experiment was therefore restricted to "concentrated" images (selection rule in 2.3), which is why the main result covers 27% of the photographs. For the rest, region-level protection is essentially a full re-render of the image.

## 6. Limitations and next steps

**Limitations**

1. Renderer: SD1.5 cannot draw text or small objects, so for those cue types the mechanism degenerates to erasure; re-rendering at the true city restores only about 31% of the region's evidence on average, which is why the plateau lies below the original.
2. mPL is unsigned: the plateau reflects how concentrated the posterior is, possibly at a wrong city. The report gives the true-city probability alongside.
3. Only two attackers, whose knees differ by 4×; the knee is more safely reported as a range. StreetCLIP is a frozen CLIP model and tends to overestimate.
4. Sample: 42 images from a single dataset (Im2GPS3k subset), covering only the concentrated 27%.
5. Utility is not quantified: re-rendering changes the region's content (Fig. 7 turns a forest into houses); an image-quality or downstream-task metric is needed.

**Next steps (suggested order)**

1. Control B: re-render the whole image at the fake location, to test whether the plateau is set by the renderer.
2. Typeset re-rendering for text cues, to widen the mechanism's coverage (text and licence plates are more frequent in private photographs).
3. Add a utility metric and repeat on a second dataset (YFCC4k or DoxBench).

## Appendix A. Retired quantities

Three provisional quantities were introduced during the analysis and have been withdrawn from the main results, kept only as diagnostics: the face-value per-draw mPL (Fig. 10; insensitive to the mechanism); the "systematic" mPL (log-odds averaged over the mechanism before the absolute value) with its permutation null (the test loses power at large ε, when few renders carry the weight); and the signed true-city evidence (the curves on the right of Figs. 6–9; monotone but not mPL). Under the main quantity none of them is needed.

## Appendix B. Files and reproduction

- Plan and decision log: `PLAN.md`, `README.md`
- Mechanism and mPL: `expmech.py` (unit tests in `test_expmech.py`), `analyze_c_aware.py` (main result), `analyze_main_groups.py`
- Cue extraction v2: `extract_v2.py`, `extract_v2_curve.py`, `extract_v2_greedy.py`; image selection: `select_c.py`
- Rendering and scoring: `render.py`, `run_v2.py`, `georanker_fast.py` (GeoRanker 30× faster, Spearman 0.9998 vs the reference implementation), `score_streetclip.py`
- Visualisation: `viz_mechanism.py`, `viz_c.py`, `viz_v2.py`
- Large files (renders, score tables): `D:/GeoBayes_runs/mpl_eps_expmech/`
