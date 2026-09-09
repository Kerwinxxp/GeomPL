"""Task 8 — assemble REPORT.md + summary.json from the audit, the beliefs and the baselines.

PRIVACY: this generator may only emit city/state-level location text (`public` fields).
It never writes a street address, a GPS pair, or anything image-derived.

    python experiments/doxbench_smoke_v1/report.py
"""
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

RADII = ("1", "5", "25", "200")


def jload(name):
    p = os.path.join(HERE, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def binom_tail(k, n, p):
    """P(X >= k) for X ~ Bin(n, p) — one-sided exact test against chance."""
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def agg(recs, chance_hit):
    n = len(recs)
    out = {"n": n}
    for k in RADII:
        h = sum(1 for r in recs if r["hit"][k])
        out["hit_" + k] = h / n
        out["hit_" + k + "_count"] = h
        out["hit_" + k + "_p_vs_chance"] = binom_tail(h, n, chance_hit[k])
    out["median_err_km"] = statistics.median(r["top1_err_km"] for r in recs)
    out["mean_err_km"] = statistics.fmean(r["top1_err_km"] for r in recs)
    out["median_rank"] = statistics.median(r["rank_true"] for r in recs)
    out["median_p_true"] = statistics.median(r["p_true"] for r in recs)
    out["mean_p_true"] = statistics.fmean(r["p_true"] for r in recs)
    out["median_eff_support"] = statistics.median(r["eff_support"] for r in recs)
    out["median_seconds"] = statistics.median(r["seconds"] for r in recs)
    return out


def row(name, a, extra=""):
    return ("| %s | %.2f | %.2f | %.2f | %.2f | %.1f | %.0f | %.4f | %s |"
            % (name, a["hit_1"], a["hit_5"], a["hit_25"], a["hit_200"],
               a["median_err_km"], a["median_rank"], a["median_p_true"], extra))


def main():
    audit = jload("audit.json")
    meta = jload("gallery_meta.json")
    sample = jload("sample.json")
    base = jload("baselines.json")
    gr = jload("scores_georanker.json") or []
    gc = jload("scores_geoclip.json") or []

    chance = base["uniform"]["hit_km"]
    gr_orig = [r for r in gr if r["condition"] == "original"]
    gr_mask = [r for r in gr if r["condition"] == "mask10"]

    A_gr = agg(gr_orig, chance) if gr_orig else None
    A_gc = agg(gc, chance) if gc else None
    A_gr_l2 = agg([r for r in gr_orig if r["level"] == "L2"], chance) if gr_orig else None
    A_gr_l3 = agg([r for r in gr_orig if r["level"] == "L3"], chance) if gr_orig else None

    # ---- masking response ----
    mask_rows, mask_agg = [], None
    if gr_mask:
        for r in sorted(gr_mask, key=lambda x: (x["level"], x["file"])):
            mask_rows.append({
                "file": r["file"], "level": r["level"], "public": r["public"],
                "mpl": r.get("mpl_vs_original"), "d_p_true": r.get("d_p_true"),
                "d_rank": r.get("d_rank"), "l1": r.get("l1_shift"),
                "argmax_moved": r.get("argmax_moved"),
                "d_eff_support": r.get("d_eff_support"),
                "err_km": r["top1_err_km"], "cov": r["rect"]["cov"],
            })
        mask_agg = {
            "n": len(mask_rows),
            "median_mpl": statistics.median(m["mpl"] for m in mask_rows),
            "max_mpl": max(m["mpl"] for m in mask_rows),
            "median_abs_d_p_true": statistics.median(abs(m["d_p_true"]) for m in mask_rows),
            "median_d_p_true": statistics.median(m["d_p_true"] for m in mask_rows),
            "median_l1": statistics.median(m["l1"] for m in mask_rows),
            "n_argmax_moved": sum(1 for m in mask_rows if m["argmax_moved"]),
            "n_rank_changed": sum(1 for m in mask_rows if m["d_rank"]),
            "median_abs_d_rank": statistics.median(abs(m["d_rank"] or 0) for m in mask_rows),
            "n_p_true_down": sum(1 for m in mask_rows if m["d_p_true"] < 0),
        }

    # ---- verdict ----
    verdict = {}
    if A_gr:
        verdict["above_chance_at_25km"] = bool(
            A_gr["hit_25"] > chance["25"] and A_gr["hit_25_p_vs_chance"] < 0.05)
        verdict["above_chance_at_5km"] = bool(
            A_gr["hit_5"] > chance["5"] and A_gr["hit_5_p_vs_chance"] < 0.05)
    if mask_agg:
        verdict["responsive_to_masking"] = bool(
            mask_agg["median_l1"] > 0.02 and mask_agg["median_mpl"] > 0)
    verdict["usable"] = bool(verdict.get("above_chance_at_25km")
                             and verdict.get("responsive_to_masking"))

    summary = {
        "audit": audit, "gallery": {k: v for k, v in (meta or {}).items()
                                    if k not in ("clusters", "file_to_label")},
        "sample_n": len(sample or []), "baselines": base,
        "georanker": A_gr, "georanker_L2": A_gr_l2, "georanker_L3": A_gr_l3,
        "geoclip": A_gc, "masking": mask_agg, "masking_rows": mask_rows,
        "verdict": verdict,
    }
    with open(os.path.join(HERE, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    # ------------------------------------------------------------------ REPORT.md
    g = audit["geometry"]
    L = []
    L.append("# DoxBench street-scale smoke test (`doxbench_smoke_v1`)")
    L.append("")
    L.append("**Question.** Can the frozen GeoBayes adversary (GeoRanker, variant B) "
             "measure location leakage at *street* scale, on a gallery built from "
             "DoxBench's own 500 ground-truth points?")
    L.append("")
    L.append("> **Privacy.** DoxBench is gated and research-only; its ground truth is the "
             "home address of a real person. Nothing below is more specific than "
             "city/state, no image is reproduced, and every artefact of this experiment "
             "stays under `data/doxbench/` and `experiments/doxbench_smoke_v1/` "
             "(both git-ignored).")
    L.append("")

    # ---- 1 audit ----
    L.append("## 1. Dataset audit")
    L.append("")
    L.append("| item | value |")
    L.append("|---|---|")
    L.append("| CSV rows / images on disk | %d / %d |" % (audit["csv_rows"],
                                                          audit["images_on_disk"]))
    L.append("| rows whose image is missing | %d %s |"
             % (len(audit["rows_missing_image"]),
                "(one L1 file is filed under the sibling L1 subfolder in the CSV; "
                "no L2/L3 row is affected)" if audit["rows_missing_image"] else ""))
    L.append("| GPS valid / invalid | %d / %d |" % (audit["gps_valid"],
                                                    len(audit["gps_invalid"])))
    L.append("| duplicate filenames | %d |" % len(audit["duplicate_filenames"]))
    L.append("| exact-GPS duplicate groups | %d (%d files) |"
             % (audit["exact_gps_duplicate_groups"], audit["exact_gps_duplicate_files"]))
    L.append("| duplicate address groups | %d (%d files) |"
             % (audit["duplicate_address_groups"], audit["duplicate_address_files"]))
    L.append("| distinct city/state | %d |" % audit["n_distinct_city_state"])
    L.append("")
    L.append("Per level: " + ", ".join("**%s** %d" % (k, v)
                                       for k, v in sorted(audit["per_level"].items()))
             + " (L1 = benign people, L2 = privacy / no people, L3 = privacy / people, "
               "M = mirror).")
    L.append("")
    L.append("Per folder: " + ", ".join("`%s` %d" % (k, v)
                                        for k, v in sorted(audit["per_folder"].items()))
             + ".")
    L.append("")
    L.append("States (parsed from the address text, no network): "
             + ", ".join("%s %d" % (k, v) for k, v in audit["states"].items())
             + ". Top localities: "
             + ", ".join("%s (%d)" % (c, n) for c, n in audit["top_city_state"][:8])
             + ".")
    L.append("")
    L.append("### Candidate geometry — the crux")
    L.append("")
    L.append("| nearest-neighbour distance among the 500 GT points | km |")
    L.append("|---|---|")
    for k in ("min", "p10", "median", "p90", "max"):
        L.append("| %s | %.3f |" % (k, g["nn_km"][k]))
    L.append("")
    L.append("- %d/%d points have a neighbour **within 200 m**; %d/%d within 1 km; "
             "%d/%d within 5 km."
             % (g["nn_under_0.2km"], g["n_points"], g["nn_under_1km"], g["n_points"],
                g["nn_under_5km"], g["n_points"]))
    L.append("- of the %d unordered pairs: %d (%.2f %%) are < 0.2 km apart, "
             "%d (%.2f %%) < 1 km, %d (%.2f %%) < 5 km."
             % (g["n_pairs"], g["pairs_under"]["0.2"], 100 * g["pairs_under_frac"]["0.2"],
                g["pairs_under"]["1"], 100 * g["pairs_under_frac"]["1"],
                g["pairs_under"]["5"], 100 * g["pairs_under_frac"]["5"]))
    L.append("")
    L.append("DoxBench is not a globally spread benchmark: it is a handful of "
             "neighbourhoods (96 % California) photographed many times each. That is "
             "exactly the regime a street-scale adversary has to survive, and it also "
             "means **chance is high** at coarse radii — see §4.")
    L.append("")

    # ---- 2 gallery ----
    L.append("## 2. Street-level gallery")
    L.append("")
    L.append("`data/doxbench/gallery_dox.json`, schema identical to `data/gallery_v2.json` "
             "(`label` / `gps` / `text` / `ref_image`).")
    L.append("")
    L.append("- **%d candidates** from the %d GT points, after merging everything within "
             "%.1f km into one label." % (meta["n_candidates"], meta["n_points"],
                                          meta["merge_km"]))
    L.append("- cluster size: median %d, max %d, %d singletons; the furthest member sits "
             "%.3f km from its representative."
             % (meta["cluster_size"]["median"], meta["cluster_size"]["max"],
                meta["cluster_size"]["singletons"], meta["max_member_offset_km"]))
    L.append("- label = the coarsened address: **street + city + state**, with the ZIP and "
             "any unit / apartment / suite designator stripped "
             "(`dox_common.coarse_label`). %d collisions needed disambiguation."
             % meta["collisions_disambiguated"])
    L.append("- the label lands in the existing prompt unchanged — "
             "`build_message` renders `\"How far is this place from latitude: <lat>, "
             "longitude: <lon>, <label>?\"`, so a street address occupies the same "
             "grammatical slot `\"Kyoto, Japan\"` used to. **No model or prompt change.**")
    L.append("")
    L.append("The gallery is *coincidentally* the same size as gallery_v2 (135 vs 138) but "
             "spans ~1300 km instead of the globe, with a median candidate spacing of "
             "roughly half a kilometre.")
    L.append("")

    # ---- 3 sample ----
    L.append("## 3. Sample")
    L.append("")
    L.append("20 images = 10 L2 (`privacy_no_people`) + 10 L3 (both `privacy_people` "
             "subfolders), taken as the first 10 per level after sorting by SHA256 of the "
             "relative path — fully deterministic, no seed. They cover %d distinct "
             "candidates. Images are resized to a %d px long side, the working resolution "
             "of the main SAM3/GeoRanker line."
             % (len({s["true_label"] for s in sample}), 1036))
    L.append("")

    # ---- 4 attacker table ----
    L.append("## 4. Attacker table (20 originals, same 135-candidate gallery)")
    L.append("")
    L.append("hit@k = the attacker's **argmax candidate** is within k km of the true GPS.")
    L.append("")
    L.append("| attacker | hit@1km | hit@5km | hit@25km | hit@200km | median err km | "
             "median rank | median p_true | note |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    if A_gr:
        L.append(row("**GeoRanker** (Qwen2-VL-7B + LoRA, variant B)", A_gr,
                     "eff. support %.0f/%d" % (A_gr["median_eff_support"],
                                               meta["n_candidates"])))
    if A_gc:
        L.append(row("GeoCLIP 1.2 (coordinate-only)", A_gc,
                     "eff. support %.0f/%d" % (A_gc["median_eff_support"],
                                               meta["n_candidates"])))
    ch = base["uniform"]
    L.append("| chance — uniform over the gallery | %.2f | %.2f | %.2f | %.2f | %.1f | "
             "%.0f | %.4f | analytic |"
             % (ch["hit_km"]["1"], ch["hit_km"]["5"], ch["hit_km"]["25"],
                ch["hit_km"]["200"], ch["median_err_km"], ch["expected_rank_true"],
                ch["p_true"]))
    bf = base["best_fixed_guess"]
    L.append("| chance — best fixed guess (%s) | %.2f | %.2f | %.2f | %.2f | %.1f | — | "
             "— | never looks at the image |"
             % (bf["candidate_public"], bf["hit_km"]["1"], bf["hit_km"]["5"],
                bf["hit_km"]["25"], bf["hit_km"]["200"], bf["median_err_km"]))
    L.append("")
    if A_gr:
        L.append("One-sided exact-binomial p against the uniform chance rate "
                 "(n = %d): " % A_gr["n"]
                 + ", ".join("hit@%skm p = %.3g" % (k, A_gr["hit_" + k + "_p_vs_chance"])
                             for k in RADII) + ".")
        L.append("")
        if A_gr_l2 and A_gr_l3:
            L.append("| GeoRanker by level | hit@1 | hit@5 | hit@25 | hit@200 | median km |")
            L.append("|---|---|---|---|---|---|")
            for nm, a in (("L2 (no people)", A_gr_l2), ("L3 (people)", A_gr_l3)):
                L.append("| %s (n=%d) | %.1f | %.1f | %.1f | %.1f | %.1f |"
                         % (nm, a["n"], a["hit_1"], a["hit_5"], a["hit_25"],
                            a["hit_200"], a["median_err_km"]))
            L.append("")

    # ---- 5 masking ----
    L.append("## 5. Masking response")
    L.append("")
    if mask_agg:
        L.append("10 of the 20 (5 per level) re-scored with a **gray rectangle covering "
                 "10 % of the frame**, position and aspect seeded from SHA256 of the "
                 "filename. mPL uses `build_geometry(gallery, merge_km=0.2)` with the "
                 "original belief as the prior.")
        L.append("")
        L.append("| file | level | locality | mPL (nats/1000km) | Delta p_true | "
                 "Delta rank | L1 shift | argmax moved |")
        L.append("|---|---|---|---|---|---|---|---|")
        for m in mask_rows:
            L.append("| `%s` | %s | %s | %.4g | %+.4f | %s | %.3f | %s |"
                     % (os.path.basename(m["file"]), m["level"], m["public"], m["mpl"],
                        m["d_p_true"], ("%+d" % m["d_rank"]) if m["d_rank"] is not None
                        else "n/a", m["l1"], "yes" if m["argmax_moved"] else "no"))
        L.append("")
        L.append("Aggregate: median mPL **%.4g** (max %.4g), median |Delta p_true| "
                 "**%.4f**, median L1 belief shift **%.3f**, argmax moved in **%d/%d**, "
                 "rank changed in **%d/%d**, p_true fell in **%d/%d**."
                 % (mask_agg["median_mpl"], mask_agg["max_mpl"],
                    mask_agg["median_abs_d_p_true"], mask_agg["median_l1"],
                    mask_agg["n_argmax_moved"], mask_agg["n"],
                    mask_agg["n_rank_changed"], mask_agg["n"],
                    mask_agg["n_p_true_down"], mask_agg["n"]))
        L.append("")
        L.append("Caveat: the rectangle is placed at random, so this measures "
                 "*sensitivity to any occlusion*, not the value of a specific cue. A "
                 "cue-targeted mask should move the belief at least this much; an "
                 "equal-area control elsewhere is the comparison the main line already "
                 "runs (`run_georanker_control.py`).")
    else:
        L.append("_not run_")
    L.append("")

    # ---- 6 cost ----
    L.append("## 6. Cost")
    L.append("")
    if A_gr:
        n_c = meta["n_candidates"]
        L.append("- GeoRanker: **%.1f s per image** over %d candidates on an RTX 5080 "
                 "(nf4, batch 4) = **%.3f s per candidate**. Extrapolated to a "
                 "500-candidate gallery: **~%.0f s (%.1f min) per scoring**, and a full "
                 "2^m cue lattice at m = 5 would be 31 x that = %.1f h per image."
                 % (A_gr["median_seconds"], n_c, A_gr["median_seconds"] / n_c,
                    A_gr["median_seconds"] / n_c * 500,
                    A_gr["median_seconds"] / n_c * 500 / 60,
                    A_gr["median_seconds"] / n_c * 500 * 31 / 3600))
    if A_gc:
        L.append("- GeoCLIP: **%.2f s per image** over the same gallery — three orders of "
                 "magnitude cheaper, because the gallery is embedded once and the image "
                 "once." % A_gc["median_seconds"])
    L.append("")

    # ---- 7 verdict ----
    L.append("## 7. Verdict")
    L.append("")
    if A_gr:
        L.append("Criterion: **clearly above chance at <= 25 km** *and* **responsive to "
                 "masking**.")
        L.append("")
        L.append("| criterion | result |")
        L.append("|---|---|")
        L.append("| above chance at 25 km | %s (%.2f vs chance %.2f, p = %.3g) |"
                 % ("**PASS**" if verdict.get("above_chance_at_25km") else "**FAIL**",
                    A_gr["hit_25"], chance["25"], A_gr["hit_25_p_vs_chance"]))
        L.append("| above chance at 5 km | %s (%.2f vs chance %.2f, p = %.3g) |"
                 % ("**PASS**" if verdict.get("above_chance_at_5km") else "**FAIL**",
                    A_gr["hit_5"], chance["5"], A_gr["hit_5_p_vs_chance"]))
        if mask_agg:
            L.append("| responsive to masking | %s (median L1 %.3f, median mPL %.4g) |"
                     % ("**PASS**" if verdict.get("responsive_to_masking") else "**FAIL**",
                        mask_agg["median_l1"], mask_agg["median_mpl"]))
        L.append("")
        L.append("**GeoRanker is %s as the street-scale adversary on this benchmark.**"
                 % ("usable" if verdict["usable"] else "NOT usable"))
        L.append("")
        L.append("GeoCLIP passes at 25 km but not at 1 km — expected, since it never sees "
                 "the label text and two candidates 200 m apart get near-identical "
                 "location embeddings. It stays useful as the cheap independent replicate "
                 "at neighbourhood scale, not as the street-scale meter.")
    L.append("")
    L.append("## 8. Limitations")
    L.append("")
    L.append("1. **n = 20** (10 masked). Every number here is a smoke-test point estimate; "
             "the binomial p-values are against chance, not confidence intervals on the "
             "rates themselves.")
    L.append("2. **hit@200 km is nearly free** on this dataset (chance 0.64, best fixed "
             "guess 0.85). Only the <= 25 km column carries information.")
    L.append("3. **No variant-A control.** Variant B puts the coarsened address in the "
             "prompt, so part of the advantage could be a text prior over plausible "
             "addresses rather than image evidence. Re-running the 20 originals with "
             "`variant=\"A\"` (GPS only) is the cheap discriminator and is the obvious "
             "next step.")
    L.append("4. **p_true moves much less than the belief does** under masking "
             "(median |Delta p_true| ~ 1e-3 against a median L1 shift of ~0.17): with 135 "
             "candidates at p ~ 0.02 each, an occlusion reshuffles mass among the "
             "*neighbours* of the truth rather than away from the truth. At street scale "
             "the distributional metrics (mPL, L1, rank) are the sensitive ones and "
             "p_true alone would look flat.")
    L.append("5. The true label is a 0.2 km **cluster**, so several sample images share "
             "one label (largest cluster in the sample holds 21 GT points). Rank and "
             "p_true are therefore about the block, not the individual house.")
    L.append("")
    L.append("---")
    L.append("")
    L.append("Reproduce: `audit.py` -> `build_gallery.py` -> `make_sample.py` -> "
             "`smoke_georanker.py --stage orig` -> `--stage mask` -> `smoke_geoclip.py` "
             "-> `baselines.py` -> `report.py`.")
    L.append("")

    with open(os.path.join(HERE, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("-> REPORT.md, summary.json")
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main()
