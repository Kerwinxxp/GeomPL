"""Variant-A control — re-score the same 20 DoxBench originals with GPS-only prompts.

Limitation 3 of REPORT.md: variant B renders the coarsened street address into the
prompt, so part of B's street-scale edge could be a *text* prior over plausible
addresses rather than image evidence.  Variant A drops the label text entirely —

    A:  "How far is this place from latitude: X, longitude: Y?"
    B:  "How far is this place from latitude: X, longitude: Y, <street, city, ST>?"

— and changes nothing else: same image, same 135-candidate gallery in the same order,
same checkpoint, same nf4 quantisation, same tau, same batch size.  Whatever A retains
is what the *image* buys the attacker.

Writes `scores_georanker_A.json` (gitignored: it is a per-image belief keyed by address).
Resumes: a file already present is never re-scored.

Run (GeoRanker venv):
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONIOENCODING=utf-8 \
      belief_elicit/.venv_gr/Scripts/python.exe \
      experiments/doxbench_smoke_v1/smoke_georanker_a.py
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import smoke_georanker as S                                          # noqa: E402

SCORES_A = os.path.join(HERE, "scores_georanker_A.json")


def load_scores():
    if os.path.exists(SCORES_A):
        with open(SCORES_A, encoding="utf-8") as f:
            return json.load(f)
    return []


def save_scores(recs):
    tmp = SCORES_A + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(recs, f, ensure_ascii=False)
    os.replace(tmp, SCORES_A)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from belief_elicit.georanker_belief import score_labels

    gallery = S.load_gallery()
    coords = {g["label"]: g["gps"] for g in gallery}
    sample = json.load(open(S.SAMPLE, encoding="utf-8"))
    recs = load_scores()
    done = {r["file"] for r in recs}

    todo = [s for s in sample if s["file"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print("gallery=%d candidates | variant=A | todo=%d" % (len(gallery), len(todo)),
          flush=True)

    t_all = time.time()
    for n, s in enumerate(todo, 1):
        t0 = time.time()
        img = S.load_image(s["file"])
        belief, rewards = score_labels(img, gallery, variant="A",
                                       batch_size=args.batch_size)
        dt = time.time() - t0
        m = S.belief_metrics(belief, s["true_label"], s["gt_gps"], coords)
        rec = {"file": s["file"], "level": s["level"], "condition": "original",
               "variant": "A", "true_label": s["true_label"], "gt_gps": s["gt_gps"],
               "public": s["public"], "seconds": dt, "n_candidates": len(gallery),
               "image_size": list(img.size), "rect": None,
               "belief": belief, "rewards": rewards}
        rec.update(m)
        recs.append(rec)
        save_scores(recs)
        print("[%d/%d] %s %-58s %6.1fs err=%8.2fkm rank=%s p_true=%.4f eff=%.1f"
              % (n, len(todo), s["level"], s["file"], dt, m["top1_err_km"],
                 m["rank_true"], m["p_true"], m["eff_support"]), flush=True)

    print("done in %.1f min -> %s" % ((time.time() - t_all) / 60, SCORES_A), flush=True)


if __name__ == "__main__":
    main()
