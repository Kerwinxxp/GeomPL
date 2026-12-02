"""Step 1b: how the vocabulary behaves on the 48 photos (SAM 3 only, no attacker).

  per word   photos with a hit, instances, median area of the word's union mask, mean score
  per photo  masks, words, share of the frame covered by any mask
  overlap    pairs of words whose union masks coincide (IoU > 0.5) in the same photo

Writes vocab_stats.json and VOCAB_REPORT.md next to this file.
  python analyze_vocab.py
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
from segment import RUNS, load_raw, photos  # noqa: E402
from vocab import GROUPS, STAR, VOCAB, WORDS  # noqa: E402

IOU_SAME = 0.5


def word_masks(key):
    """Union mask and mean score per word that hit."""
    masks, names, scores = load_raw(key)
    out = {}
    for w in dict.fromkeys(names.tolist()):
        sel = names == w
        out[w] = (masks[sel].any(0), float(scores[sel].mean()), int(sel.sum()))
    return out


def main():
    plan = photos()
    keys = [p["key"] for p in plan if (RUNS / "masks_raw" / f"{p['key']}.npz").exists()]
    per_word = {w: dict(photos=0, instances=0, areas=[], scores=[]) for w in WORDS}
    per_photo, same = [], Counter()
    for key in keys:
        wm = word_masks(key)
        cover = np.zeros(next(iter(wm.values()))[0].shape, bool) if wm else None
        for w, (m, s, n) in wm.items():
            d = per_word[w]
            d["photos"] += 1
            d["instances"] += n
            d["areas"].append(float(m.mean()))
            d["scores"].append(s)
            cover |= m
        ws = list(wm)
        for i, a in enumerate(ws):
            for b in ws[i + 1:]:
                inter = (wm[a][0] & wm[b][0]).sum()
                if inter and inter / (wm[a][0] | wm[b][0]).sum() > IOU_SAME:
                    same[tuple(sorted((a, b)))] += 1
        per_photo.append(dict(key=key, masks=int(sum(v[2] for v in wm.values())), words=len(wm),
                              covered=float(cover.mean()) if wm else 0.0))
    stats = dict(n_photos=len(keys), per_photo=per_photo,
                 per_word={w: dict(photos=d["photos"], instances=d["instances"],
                                   median_area=float(np.median(d["areas"])) if d["areas"] else None,
                                   mean_score=float(np.mean(d["scores"])) if d["scores"] else None)
                           for w, d in per_word.items()},
                 same_region_pairs={" / ".join(k): v for k, v in same.most_common()})
    (HERE / "vocab_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")

    cov = np.array([p["covered"] for p in per_photo])
    L = [f"# Vocabulary v2 on {len(keys)} photos (SAM 3 only)\n",
         f"{len(WORDS)} words, {len(STAR)} location-specific (*).  Threshold 0.5.\n",
         f"- frame covered by at least one mask: mean {100 * cov.mean():.0f}%, median {100 * np.median(cov):.0f}%, "
         f"min {100 * cov.min():.0f}%, photos under 80%: {(cov < 0.8).sum()}",
         f"- words that hit per photo: median {np.median([p['words'] for p in per_photo]):.0f} "
         f"(min {min(p['words'] for p in per_photo)}, max {max(p['words'] for p in per_photo)})",
         f"- words with no hit on any photo: {sum(d['photos'] == 0 for d in per_word.values())}\n",
         "## Per word\n", "| group | word | sources | photos | instances | median area | mean score |", "|---|---|---|---|---|---|---|"]
    for g in GROUPS:
        for v in sorted((v for v in VOCAB if v["group"] == g), key=lambda v: -per_word[v["word"]]["photos"]):
            d = stats["per_word"][v["word"]]
            L.append(f"| {g} | {'*' if v['star'] else ''}{v['word']} | {v['sources']} | {d['photos']} | {d['instances']} | "
                     + (f"{100 * d['median_area']:.1f}% | {d['mean_score']:.2f} |" if d["photos"] else "- | - |"))
    L += ["\n## Words that mark the same region (IoU of the two union masks > 0.5), photos\n",
          "| pair | photos |", "|---|---|"] + [f"| {k} | {v} |" for k, v in stats["same_region_pairs"].items()]
    (HERE / "VOCAB_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
