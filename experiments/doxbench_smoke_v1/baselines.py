"""Task 7 — chance level for the street-scale gallery.

Every attacker number has to be read against what a *content-blind* guesser gets on this
particular geometry, because the 135 candidates are not spread over the world: 96 % of
them sit in California and many sit on the same block.  Two references:

`uniform`  the attacker draws a candidate uniformly at random from the gallery.
           hit@k = mean over the sample images of |{c : d(c, GT) <= k}| / N.
           E[rank of the true label] = (N + 1) / 2, p_true = 1 / N.

`prior`    the attacker always names the single candidate that minimises expected error
           over the *whole* 500-point ground truth (the "guess the modal neighbourhood"
           strategy).  This is the strongest attacker that never looks at the image, and
           it is the honest floor for hit@200 km on a dataset this concentrated.

Writes `baselines.json`.

    python experiments/doxbench_smoke_v1/baselines.py
"""
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import dox_common as C                                    # noqa: E402
from belief_elicit.geometry import haversine_km           # noqa: E402

OUT = os.path.join(HERE, "baselines.json")
RADII = (1, 5, 25, 200)


def main():
    gallery = json.load(open(C.GALLERY, encoding="utf-8"))
    sample = json.load(open(os.path.join(HERE, "sample.json"), encoding="utf-8"))
    N = len(gallery)
    gps = [g["gps"] for g in gallery]

    # ---- uniform over the gallery ----
    per_img_hit = {k: [] for k in RADII}
    per_img_med = []
    for s in sample:
        d = sorted(haversine_km(g[0], g[1], s["gt_gps"][0], s["gt_gps"][1]) for g in gps)
        for k in RADII:
            per_img_hit[k].append(sum(1 for x in d if x <= k) / N)
        per_img_med.append(statistics.median(d))
    uniform = {
        "n_candidates": N,
        "hit_km": {str(k): sum(v) / len(v) for k, v in per_img_hit.items()},
        "median_err_km": statistics.median(per_img_med),
        "expected_rank_true": (N + 1) / 2,
        "p_true": 1.0 / N,
        "eff_support": float(N),
    }

    # ---- best content-blind fixed guess, fitted on all 500 GT points ----
    all_pts = [(float(r["latitude"]), float(r["longitude"])) for r in C.rows()]
    best, best_med = None, None
    for i, g in enumerate(gps):
        med = statistics.median(haversine_km(g[0], g[1], p[0], p[1]) for p in all_pts)
        if best_med is None or med < best_med:
            best, best_med = i, med
    d_sample = [haversine_km(gps[best][0], gps[best][1], s["gt_gps"][0], s["gt_gps"][1])
                for s in sample]
    prior = {
        "strategy": "fixed argmax = gallery candidate minimising median km to all 500 GT points",
        "candidate_index": best,
        "candidate_public": C.public_label(
            next(r["address"] for r in C.rows()
                 if abs(float(r["latitude"]) - gps[best][0]) < 1e-9
                 and abs(float(r["longitude"]) - gps[best][1]) < 1e-9)),
        "median_km_to_all_500": best_med,
        "hit_km": {str(k): sum(1 for x in d_sample if x <= k) / len(d_sample)
                   for k in RADII},
        "median_err_km": statistics.median(d_sample),
    }

    out = {"uniform": uniform, "best_fixed_guess": prior, "radii_km": list(RADII)}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    print("uniform over %d candidates:" % N)
    print("  hit@k  " + "  ".join("%dkm=%.3f" % (k, uniform["hit_km"][str(k)])
                                  for k in RADII))
    print("  median err %.1f km | E[rank] %.1f | p_true %.5f"
          % (uniform["median_err_km"], uniform["expected_rank_true"], uniform["p_true"]))
    print("best fixed guess (%s):" % prior["candidate_public"])
    print("  hit@k  " + "  ".join("%dkm=%.3f" % (k, prior["hit_km"][str(k)])
                                  for k in RADII))
    print("  median err on the 20-image sample: %.1f km" % prior["median_err_km"])
    print("->", OUT)


if __name__ == "__main__":
    main()
