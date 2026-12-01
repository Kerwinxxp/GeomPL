# mPL vs epsilon with an exponential mechanism on the city set

Started 2026-09-24. Plan and rationale: [PLAN.md](PLAN.md).

Protection mechanism: sample L' from the exponential mechanism on the 137 candidate cities
(`w ∝ exp(−ε·d(L,L')/2)`, ε in nats / 1000 km, the same unit as mPL), then re-render one cue
category's region "as at L'" with SD1.5 inpainting. Attacker: GeoRanker (second attacker
StreetCLIP, not yet run). Categories: environment, architecture, commercial/cultural.

## Status and decisions

- **E0 renderer check (2026-09-24, 10 images per category)** — `results/e0_report*.md`.
  Far-city decoy gain (median, share of images > 0), GeoRanker / StreetCLIP:
  environment +0.18 (70%) / +0.18 (90%); architecture +0.58 (90%) / +1.26 (90%);
  commercial/cultural −0.06 (30%) / +0.48 (90%). Single-render seed noise is 0.2–0.8 nats.
- **Deviation from the pre-registered gate:** commercial/cultural fails for GeoRanker but passes for
  StreetCLIP, and the renders visibly change clothing to match the target city
  (`D:/GeoBayes_runs/mpl_eps_expmech/e0/commercial/sheet_1.png`). In this dataset the category is
  mostly clothing and carried objects, which GeoRanker barely uses (original vs erase changes its
  true-city log-belief by only +0.04 nats). The failure is attacker insensitivity, not a broken
  renderer, so commercial is kept in E1; a flat GeoRanker curve is an expected result.
- **E1 design change before launch:** the 10 cities nearest the true city get 3 seeds (they carry
  the weight at large ε, where single-render noise would otherwise dominate); all others 1 seed.
- E1 runs via `chain_e1.sh`: 10 images per category first, then 50 (architecture 50 and commercial
  42 available). Log: `D:/GeoBayes_runs/mpl_eps_expmech/e1_log.txt`.

- **2026-09-25, cue extraction diagnosed (E1 extension abandoned):** the original cue masks remove no more
  GeoRanker evidence than random blocks of equal area (`diag_residual.py`, `v1_mining.py`). New extraction
  v2 (`extract_v2.py`: DoxBench-style CoT clue list + scene-substrate checklist, no 40% box cap, 2 residual
  rounds) beats random at every area (`results/extract_v2_*`), but evidence is spread over the scene.
- **Experiment C (main, GeoRanker only):** images whose evidence is concentrated — a v2 cue set of <= 30% of
  the frame removes >= 50% of GeoRanker's evidence (`select_c.py --mode geo`), confirmed with a location-free
  SD re-render (>= 30% drop): 42 of 174 images. The mechanism re-renders only that cue set (`run_v2.py
  --stage c1`); summaries `analyze_e1.py --stage c1`, `analyze_c.py`, examples `viz_c.py`.
  B (all cues, ~whole image) and StreetCLIP are on hold.

## Reports

`REPORT_zh.md` / `REPORT_zh.pdf` (Chinese) and `REPORT_en.md` / `REPORT_en.pdf` (English), written 2026-09-26 for the
advisor; rebuild with `python build_report_pdf.py REPORT_zh.md REPORT_en.md`. Figures: `results/fig_mech_*.png`
(mechanism), `results/fig_main_*.png` (main curves), `results/viz_c/*_report.png` (examples).

## Main quantity (decided 2026-09-26)

**mPL of a mechanism-aware attacker on the protected-region channel**, original formula unchanged. The exterior
of the region is not protected, so its evidence is the prior (the scorer's belief q_E on the location-free erase);
the region's likelihood of "rendered at c''" is q_I(c'') / q_E(c''); the attacker knows L' ~ W_eps(.|L) and forms
P(L=a | I, E) ∝ q_E(a) Σ_c'' W_eps(c''|a) q_I(c'')/q_E(c''); mPL(a,b) = |log post-odds − log prior-odds| / d(a,b),
mean or max over city pairs. It is 0 at eps=0, ≤ eps exactly, and equals the region evidence of the true-city render
as eps → ∞; the ceiling is the original image's region evidence (q_orig / q_E). Exterior leakage (q_E vs uniform) is
reported separately and is outside the guarantee. (Until the evening of 2026-09-26 the whole-image q_I was used as the
likelihood, which let exterior evidence into the curve; the PDF reports still show those numbers.)
Script: `analyze_c_aware.py` → `results/main_<attacker>.{md,json}`, `fig_main_*.png`.

Retired from the main results (kept only as diagnostics in `analyze_e1.py` / `analyze_c.py`): face-value
per-draw mPL (flat in eps by construction for a mechanism-unaware attacker), the "systematic" weight-averaged
mPL with its permutation null, and the signed true-city evidence.

## Where everything lives (delete both folders to remove the experiment)

| What | Where |
|---|---|
| Code, plan, per-city descriptors, analysis outputs | `experiments/mpl_eps_expmech/` |
| Renders, score tables, diffusers install, GPT-4o cache | `D:/GeoBayes_runs/mpl_eps_expmech/` |

Nothing was installed into shared environments: GPU scripts run the uv CPython 3.12 with
`belief_elicit/.venv_gr` site-packages plus `D:/GeoBayes_runs/mpl_eps_expmech/pydeps` (diffusers 0.35.2).

## Files

| File | Role |
|---|---|
| `runtime.py` | paths, GPU environment bootstrap |
| `data.py` | gallery geometry (2 km merge → 137 cities), images + true city, category masks, image selection |
| `expmech.py` | mechanism, systematic / per-draw / ideal mPL, decoy gain, aggregation (pure numpy) |
| `test_expmech.py` | unit tests (`python -m pytest experiments/mpl_eps_expmech -q`) |
| `georanker_fast.py` | GeoRanker scoring with a shared image prefix (~30× faster; see `validate_fast.py`) |
| `descriptors.py` → `descriptors.json` | per-city visual descriptors for the prompts (GPT-4o, depends on the city only) |
| `render.py` | SD1.5 inpainting renderer; original region pixels never reach the model |
| `run.py` | render phase then score phase, resumable (`--stage e0|e1 --category … --n …`) |
| `scores.py` | loads score tables into merged log-beliefs |
| `analyze_e0.py` | renderer check (decoy gain) → `results/e0_*` |
| `analyze_e1.py` | mPL–ε curves → `results/e1_*`, `results/fig_e1_*.png` |
| `contact_sheet.py` | visual QA sheet of one image's releases |

## Commands

```bash
PY=~/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe
$PY experiments/mpl_eps_expmech/run.py --stage e0 --category environment --n 10
python experiments/mpl_eps_expmech/analyze_e0.py
$PY experiments/mpl_eps_expmech/run.py --stage e1 --category environment --n 10
python experiments/mpl_eps_expmech/analyze_e1.py
```
