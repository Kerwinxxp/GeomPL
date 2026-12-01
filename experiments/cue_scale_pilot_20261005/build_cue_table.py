"""Build the cue table: the single list of sensitive cue regions that later experiments (perturbing,
replacing, attacking) read.  Scheme B, chosen by the user on 2026-10-11: LLM cues that pass the
attacker's filter; rest blocks are not included.

Rule.  A measured LLM cue (the three of select_cases.py) is in the table if, on the 7-player Shapley
estimate of analyze_gapfill.py (GeoCLIP, K = 4), its evidence density exceeds the photo's average at
MIN_SCALES or more of the 8 scales.  Same rule as gapfill_refine.py used for the rest blocks.

Writes cue_extract/cue_table_v1/
  cue_table.json   one record per photo: key, image_id, path, size, gps, and per measured cue its
                   name, category, area, evidence profile, scales passed, selected
  masks/<key>.npz  c0, c1, c2: the cue regions (dilated SAM3 masks, the regions that were measured)
  STATS.md, stats.json, fig_stats.png/.pdf   descriptive statistics of the 48 photos

The evidence figures in STATS.md that describe the selected set are cross-fitted (cues chosen with
the same rule on one seed half, evidence measured on the other half).
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

C.activate("streetclip")

import numpy as np  # noqa: E402

from cue_extract.common import cue_masks  # noqa: E402

MIN_SCALES = 5
OUT = C.ROOT / "cue_extract/cue_table_v1"
R = np.array(C.RADII)


def passes(P, area, total):
    return (P / area[:, None] > total[None]) & (total[None] > 0)


def main():
    plan = json.loads((C.RUNS / "plan.json").read_text(encoding="utf-8"))
    shap = json.loads((C.RUNS / "gapfill_shapley.json").read_text(encoding="utf-8"))
    (OUT / "masks").mkdir(parents=True, exist_ok=True)
    table, raw_all, raw_usable, raw_cats = [], [], [], Counter()
    half = dict(sel_ev=np.zeros(len(R)), tot=np.zeros(len(R)), area=[])
    for p in plan:
        key, x = p["key"], shap[p["key"]]
        P, area, total = np.array(x["phi"]), np.array(x["area"]), np.array(x["total"])
        ok = passes(P, area, total)[:3]
        masks = np.load(C.RUNS / "masks" / f"{key}.npz")
        np.savez_compressed(OUT / "masks" / f"{key}.npz", **{f"c{k}": masks[f"r{k}"] for k in range(3)})
        rec = json.loads((C.SAM3 / (p["image_id"] + ".json")).read_text(encoding="utf-8"))
        usable = cue_masks(str(C.SAM3 / (p["image_id"] + ".json")))
        raw_all.append(len(rec["geo_privacy_cues"]))
        raw_usable.append(len(usable[0]))
        raw_cats.update(c or "other" for c in usable[1])
        cues = [dict(index=k, name=c["name"], category=c["category"], area=float(masks[f"r{k}"].mean()),
                     evidence_nats={int(r): float(v) for r, v in zip(R, P[k])},
                     scales_passed=int(ok[k].sum()), selected=bool(ok[k].sum() >= MIN_SCALES))
                for k, c in enumerate(p["cues"])]
        table.append(dict(key=key, image_id=p["image_id"], path=str(Path(p["path"]).relative_to(C.ROOT)).replace("\\", "/"),
                          size=p["size"], gps=p["gps"], n_llm_cues=raw_all[-1], n_llm_cues_with_mask=raw_usable[-1],
                          photo_evidence_nats={int(r): float(v) for r, v in zip(R, total)}, cues=cues))
        # cross-fitted evidence of the selected set: rule applied on one half, evidence read on the other
        for sel, ev in ("AB", "BA"):
            Ps, Pe = np.array(x[sel]), np.array(x[ev])
            pick = passes(Ps, area, np.array(x["tot" + sel]))[:3].sum(1) >= MIN_SCALES
            half["sel_ev"] += 0.5 * Pe[:3][pick].sum(0)
            half["tot"] += 0.5 * np.array(x["tot" + ev])
            half["area"].append(area[:3][pick].sum())
    meta = dict(version="v1", scheme="B: LLM cues that pass the attacker filter", attacker="GeoCLIP, tau = 1.33",
                rule=f"7-player Shapley evidence density above the photo's average at >= {MIN_SCALES} of {len(R)} scales",
                scales_km=R.tolist(), n_photos=len(table))
    (OUT / "cue_table.json").write_text(json.dumps(dict(meta=meta, photos=table), indent=1, ensure_ascii=False),
                                        encoding="utf-8")

    cues = [c for t in table for c in t["cues"]]
    sel = [c for c in cues if c["selected"]]
    per_photo = [sum(c["selected"] for c in t["cues"]) for t in table]
    cats = sorted(Counter(c["category"] for c in cues).items(), key=lambda kv: -kv[1])
    by_cat = {cat: dict(measured=n, selected=sum(c["selected"] for c in cues if c["category"] == cat),
                        llm_with_mask=raw_cats.get(cat, 0),
                        median_area=float(np.median([c["area"] for c in cues if c["category"] == cat])))
              for cat, n in cats}
    stats = dict(n_photos=len(table), llm_cues_per_photo=dict(Counter(raw_all)), llm_cues_total=int(sum(raw_all)),
                 llm_cues_with_mask_per_photo=dict(Counter(raw_usable)), llm_cues_with_mask_total=int(sum(raw_usable)),
                 llm_categories_with_mask=dict(raw_cats), measured=len(cues), selected=len(sel),
                 selected_per_photo=dict(Counter(per_photo)), by_category=by_cat,
                 scales_passed=dict(Counter(c["scales_passed"] for c in cues)),
                 area_measured_median=float(np.median([c["area"] for c in cues])),
                 area_selected_median=float(np.median([c["area"] for c in sel])),
                 area_dropped_median=float(np.median([c["area"] for c in cues if not c["selected"]])),
                 selected_area_per_photo_mean=float(np.mean([sum(c["area"] for c in t["cues"] if c["selected"]) for t in table])),
                 measured_area_per_photo_mean=float(np.mean([sum(c["area"] for c in t["cues"]) for t in table])),
                 crossfit_evidence_share={int(r): float(v) for r, v in zip(R, half["sel_ev"] / half["tot"])},
                 crossfit_area_mean=float(np.mean(half["area"])))
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")

    dist = lambda d: ", ".join(f"{k}: {v}" for k, v in sorted(d.items()))  # noqa: E731
    L = [f"# Cue table v1: statistics ({len(table)} photos)\n",
         f"Scheme B.  Attacker {meta['attacker']}.  Rule: {meta['rule']}.\n",
         "## 1  What the LLM extracted on these photos\n",
         f"- cues proposed by the LLM: {sum(raw_all)} (per photo, count: photos -> {dist(Counter(raw_all))})",
         f"- cues with a usable SAM3 mask: {sum(raw_usable)} (per photo -> {dist(Counter(raw_usable))})",
         f"- measured by the attacker: {len(cues)} = the 3 largest non-overlapping cues per photo (1-35% of the frame each)\n",
         "## 2  Categories\n",
         "| category | LLM cues with mask | measured | in the table | pass rate | median area of measured |",
         "|---|---|---|---|---|---|"]
    for cat, d in by_cat.items():
        L.append(f"| {cat} | {d['llm_with_mask']} | {d['measured']} | {d['selected']} | "
                 f"{100 * d['selected'] / d['measured']:.0f}% | {100 * d['median_area']:.1f}% |")
    L.append(f"| all | {sum(raw_usable)} | {len(cues)} | {len(sel)} | {100 * len(sel) / len(cues):.0f}% | "
             f"{100 * stats['area_measured_median']:.1f}% |")
    L += ["\n## 3  Cues per photo in the table\n",
          "| cues in the table | 0 | 1 | 2 | 3 |", "|---|---|---|---|---|",
          "| photos | " + " | ".join(str(Counter(per_photo).get(k, 0)) for k in range(4)) + " |",
          f"\nScales passed per measured cue (0-8 -> cues): {dist(Counter(c['scales_passed'] for c in cues))}\n",
          "## 4  Area and evidence\n",
          f"- median area of a cue: in the table {100 * stats['area_selected_median']:.1f}%, dropped "
          f"{100 * stats['area_dropped_median']:.1f}% of the frame",
          f"- area per photo: measured cues {100 * stats['measured_area_per_photo_mean']:.0f}%, cues in the table "
          f"{100 * stats['selected_area_per_photo_mean']:.0f}% (mean)",
          "- share of the photos' evidence held by the selected cues, cross-fitted "
          f"(mean selected area {100 * stats['crossfit_area_mean']:.0f}%):",
          "\n| r km | " + " | ".join(str(r) for r in R) + " |", "|---|" + "---|" * len(R),
          "| evidence share | " + " | ".join(f"{100 * v:.0f}%" for v in half["sel_ev"] / half["tot"]) + " |"]
    (OUT / "STATS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
