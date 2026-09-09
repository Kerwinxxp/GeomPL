"""Pick the two case-study images for `RUN_POST_LATTICE.cmd`, from the Shapley file alone.

`belief_elicit.plot_case_study` takes image-id *prefixes* on the command line.  The
DoxBench runner hard-codes two ids that were chosen by hand; this pilot chooses them
mechanically so the runner needs no editing between runs:

  1. the image with the largest ``vN`` (the most movable evidence the cue vocabulary has);
  2. the image with the strongest **negative** SII (the sharpest redundancy / suppression
     between two cues) among the images with m >= 2 interactions;

and, when the SII rule finds nothing (no image with a negative interaction), it falls
back to "the next image with m >= 3, else the next image by vN".  The two picks are
always distinct.

**Only images with at least one interaction are eligible.**  `plot_case_study.plot_one`
annotates the figure with `min(r["sii"])`, which raises on a single-player game, so an
m == 1 image (or an image the mask de-duplication collapsed to one player) can never be
a case.  That is the whole reason this filter exists.

Prints the ids space-separated on one line, so a .cmd can capture them with `for /f`.
Prints nothing at all (and exits 1) when the Shapley file is missing or has no eligible
row, which is the signal the runner uses to skip the case-study step.

    python experiments/yfcc4k_v1/pick_cases.py experiments/yfcc4k_v1/results/shapley_v3_yfcc20.json
"""
import json
import os
import sys


def pick(rows):
    """[shapley_v3 record, ...] -> [id, id] (or fewer, when there are fewer rows)."""
    rows = [r for r in rows if r.get("cues") and (r.get("sii") or {})]
    if not rows:
        return []
    picks = []

    top_v = max(rows, key=lambda r: (r.get("vN") if r.get("vN") is not None else float("-inf")))
    picks.append(top_v["image_id"])

    def min_sii(r):
        vals = [v for v in (r.get("sii") or {}).values() if v is not None]
        return min(vals) if vals else None

    neg = [(min_sii(r), r) for r in rows if r["image_id"] not in picks]
    neg = [(s, r) for s, r in neg if s is not None and s < 0]
    if neg:
        picks.append(min(neg, key=lambda t: t[0])[1]["image_id"])
    else:
        rest = [r for r in rows if r["image_id"] not in picks]
        big = [r for r in rest if r.get("n_cues", 0) >= 3]
        pool = big or rest
        if pool:
            picks.append(max(pool, key=lambda r: (r.get("vN") or 0.0))["image_id"])
    return picks


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else ""
    if not path or not os.path.exists(path):
        return 1
    try:
        rows = json.load(open(path, encoding="utf-8"))
    except Exception:
        return 1
    picks = pick(rows)
    if not picks:
        return 1
    print(" ".join(picks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
