"""E0 renderer check: does rendering the region "as at c'" move GeoRanker's belief toward c'?

Per image and category, with the E0 cities (true city, 2 nearest, 3 mid, 4 far; seeds averaged):
  decoy gain g(c') = log q_{c'}(c') - mean_{c'' != c'} log q_{c''}(c')      (expmech.decoy_gain)
grouped by d(L, c'): self (c' = L), near (<500 km), mid (500-2000), far (>=2000).
Pass rule fixed in PLAN.md: median image-level far gain > 0 and >= 70% of images positive.
Also: seed noise of log q_{c'}(c'), original-vs-erase evidence for the true city.
Output: results/e0_summary.json, results/e0_report.md
Run: python experiments/mpl_eps_expmech/analyze_e0.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runtime import ROOT  # noqa: E402

sys.path.insert(0, str(ROOT))
import data  # noqa: E402
import expmech as em  # noqa: E402
import scores  # noqa: E402

RESULTS = HERE / "results"
CLASSES = ["self", "near", "mid", "far"]


def distance_class(d_km, is_self):
    return "self" if is_self else "near" if d_km < 500 else "mid" if d_km < 2000 else "far"


def boot_median_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(x, size=(n, len(x)), replace=True), axis=1)
    return [float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))]


def analyse(category, attacker="georanker"):
    jobs, table = scores.load("e0", category, attacker)
    D = data.geometry()["D_km"]
    per_image = []
    for item in jobs["images"]:
        rows = table.get(item["image_id"])
        if not rows or not scores.complete(item, rows):
            continue
        L, cities = item["gt_cluster"], item["cities"]
        logq = np.stack([scores.seed_mean(rows[c]) for c in cities])
        g = em.decoy_gain(logq, np.array(cities))
        cls = [distance_class(D[L, c], c == L) for c in cities]
        noise = [abs(rows[c][0][c] - rows[c][1][c]) for c in cities]
        orig, erase = rows["original"][0], scores.seed_mean(rows["erase"])
        per_image.append(dict(
            image_id=item["image_id"], true=item["gt_label"], mask_frac=item["mask_frac"],
            gain={k: float(np.mean([gi for gi, ci in zip(g, cls) if ci == k])) for k in CLASSES
                  if k in cls},
            seed_noise=float(np.mean(noise)),
            orig_minus_erase_true=float(orig[L] - erase[L]),
            orig_p_true=float(np.exp(orig[L])), erase_p_true=float(np.exp(erase[L]))))
    far = [r["gain"]["far"] for r in per_image if "far" in r["gain"]]
    summ = dict(category=category, n_images=len(per_image))
    for k in CLASSES:
        v = [r["gain"][k] for r in per_image if k in r["gain"]]
        if v:
            summ[f"gain_{k}_median"] = float(np.median(v))
            summ[f"gain_{k}_ci95"] = boot_median_ci(v)
            summ[f"gain_{k}_frac_positive"] = float(np.mean(np.array(v) > 0))
    summ["seed_noise_median"] = float(np.median([r["seed_noise"] for r in per_image]))
    summ["orig_minus_erase_true_median"] = float(np.median([r["orig_minus_erase_true"] for r in per_image]))
    summ["pass"] = bool(far and np.median(far) > 0 and np.mean(np.array(far) > 0) >= 0.7)
    return summ, per_image


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--attacker", choices=list(scores.SCORE_FILE), default="georanker")
    attacker = ap.parse_args().attacker
    tag = "" if attacker == "georanker" else f"_{attacker}"
    RESULTS.mkdir(exist_ok=True)
    out, lines = {}, ["# E0 renderer check (GeoRanker, SD1.5 text-conditioned inpainting)", "",
                      "Decoy gain g(c') = log q_{c'}(c') - mean over the other renders of log q(c'), in nats; "
                      "per image averaged within each distance class, then median over images "
                      "(95% bootstrap CI). Pass: far median > 0 and >= 70% of images positive.", "",
                      "| category | n | self | near (<500 km) | mid | far (>=2000 km) | far >0 | seed noise | "
                      "orig - erase (true city) | pass |", "|---|---|---|---|---|---|---|---|---|---|"]
    for cat in data.CATEGORIES:
        try:
            summ, per = analyse(cat, attacker)
        except FileNotFoundError:
            continue
        out[cat] = dict(summary=summ, images=per)

        def cell(k):
            m = summ.get(f"gain_{k}_median")
            return "-" if m is None else f"{m:+.3f} [{summ[f'gain_{k}_ci95'][0]:+.2f}, {summ[f'gain_{k}_ci95'][1]:+.2f}]"
        lines.append(f"| {cat} | {summ['n_images']} | {cell('self')} | {cell('near')} | {cell('mid')} | "
                     f"{cell('far')} | {summ.get('gain_far_frac_positive', float('nan')):.0%} | "
                     f"{summ['seed_noise_median']:.3f} | {summ['orig_minus_erase_true_median']:+.3f} | "
                     f"{'yes' if summ['pass'] else 'no'} |")
    (RESULTS / f"e0_summary{tag}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    (RESULTS / f"e0_report{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
