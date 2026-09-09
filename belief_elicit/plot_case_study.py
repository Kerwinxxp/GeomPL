"""Per-image case study: raw single-cue mPL vs Shapley phi, annotated with the SII.

Left = the image with coloured cue masks; middle = single-cue mPL (the baseline, which
double-counts); right = Shapley phi (corrected, sum phi = v(N)). Middle and right share the
order and the colours, so the redistribution of shared mass is visible directly. The
strongest interaction pair (overlap / backup) is annotated at the bottom.

Run: python -m belief_elicit.plot_case_study 158307292 754780171

For a private dataset (DoxBench) add `--anon`: the title becomes a neutral running index,
the bar labels drop the cue names for their category words (a DoxBench cue name can be a
house number or a street-name plate), the file name is the address-free `image_id`, and any
cue that names a person — plus any region given by `--blur-boxes` — is Gaussian-blurred in
the image panel.

    python -m belief_elicit.plot_case_study dox_L2_120 \
        --shapley data/doxbench/shapley_v3_dox20.json \
        --cue-dir data/doxbench/results_sam3 \
        --src data/doxbench/subset_dox20.jsonl \
        --outdir data/doxbench/figures_case --anon --anon-prefix "DoxBench image"
"""
import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFilter

from belief_elicit.cues import cue_unions
from belief_elicit.plotstyle import CUE_COLORS as COLORS, apply_style, save
from belief_elicit.results import (FIGDIR, SAM3_DIR, SHAPLEY_V2 as DATA, image_path,
                                   load_shapley, load_subsets)

apply_style()

#: cue names / categories that denote a person; their pixels are blurred under --anon
PERSON_RE = re.compile(r"\b(person|people|pedestrian|passer[- ]?by|face|human|child|"
                       r"man|woman|boy|girl|cyclist|driver|crowd)\b", re.I)


def person_mask(cues, unions, boxes, shape):
    """Union of the pixels that must be blurred: person-like cues + explicit boxes."""
    u = np.zeros(shape, bool)
    for c, m in zip(cues, unions):
        if PERSON_RE.search(f"{c.get('cue') or ''} {c.get('category') or ''}"):
            u |= m
    H, W = shape
    for x0, y0, x1, y1 in boxes or []:
        # accept both pixel coordinates and fractions of the frame
        if max(x0, y0, x1, y1) <= 1.0:
            x0, x1, y0, y1 = x0 * W, x1 * W, y0 * H, y1 * H
        u[int(max(0, y0)):int(min(H, y1)), int(max(0, x0)):int(min(W, x1))] = True
    return u


def plot_one(r, idx=1, cue_dir=SAM3_DIR, subsets=None, outdir=FIGDIR, anon=False,
             anon_prefix="image", blur_boxes=None):
    iid = r["image_id"]
    cues = r["cues"]
    m = len(cues)
    unions, (W, H) = cue_unions(cue_dir, iid)
    # a shapley_v3 record's players are merged groups: rebuild each player's pixels from
    # its member cues so len(unions) == len(cues) (shapley_v2 records have no members)
    if any(c.get("member_indices") for c in cues):
        unions = [np.logical_or.reduce([unions[k] for k in c["member_indices"]])
                  for c in cues]
    if subsets is None:
        subsets = load_subsets()
    img = Image.open(image_path(subsets[iid])).resize((W, H)).convert("RGB")

    fig = plt.figure(figsize=(15, max(4.2, 0.7 * m + 2.6)))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1], wspace=0.28)
    axL = fig.add_subplot(gs[0]); axM = fig.add_subplot(gs[1]); axR = fig.add_subplot(gs[2])

    # left: the image with its masks
    ov = np.asarray(img).astype(float).copy()
    if anon:
        blur_m = person_mask(cues, unions, blur_boxes, (H, W))
        if blur_m.any():
            bl = np.asarray(img.filter(ImageFilter.GaussianBlur(max(6, min(W, H) // 40))),
                            float)
            ov[blur_m] = bl[blur_m]
            print(f"  {iid}: blurred {int(blur_m.sum())} px of person/redacted region")
    for k, u in enumerate(unions):
        col = np.array(matplotlib.colors.to_rgb(COLORS[k % len(COLORS)])) * 255
        ov[u] = 0.45 * ov[u] + 0.55 * col
    axL.imshow(ov.astype(np.uint8)); axL.set_xticks([]); axL.set_yticks([])
    for k, u in enumerate(unions):
        ys, xs = np.nonzero(u)
        if len(xs):
            axL.text(xs.min() + 3, ys.min() + 3, str(k + 1), color="white", fontsize=12,
                     fontweight="bold", va="top",
                     bbox=dict(boxstyle="round,pad=0.15", fc=COLORS[k % len(COLORS)], ec="none"))
    title = f"{anon_prefix} {idx:02d}" if anon else r["place"]
    axL.set_title(f"{title} — {m} cues", fontsize=11, loc="left")

    # layout: m cue bars + a blank row + 2 summary bars (the sum and v(N)) in dark gray
    SUM, JOINT, GRAY = "#78909C", "#37474F", "#B0BEC5"
    v = [cues[k]["v_single"] for k in range(m)]
    phi = [cues[k]["phi"] for k in range(m)]
    sum_v = sum(v)
    cols = [COLORS[k % len(COLORS)] for k in range(m)]
    # under --anon the cue name is dropped for its category word: a DoxBench cue name can
    # itself be the address ("House number 2528", "Denker Ave street sign")
    ncue = [f"{k+1}. {((cues[k]['category'] or 'unknown') if anon else cues[k]['cue'])[:22]}"
            for k in range(m)]
    # y positions: cues on top, summaries below, one row apart
    y_cue = np.arange(m)[::-1] + 2.0
    y_sum, y_joint = 0.9, 0.0
    xmax = max(max(v), max(phi), sum_v, r["vN"]) * 1.30

    # ---- middle column: singles + sum v({k}) + v(N) ----
    axM.barh(y_cue, v, color=cols, edgecolor="white", zorder=3)
    for yi, val in zip(y_cue, v):
        axM.text(val + xmax * 0.015, yi, f"{val:.3f}", va="center", fontsize=8.5)
    axM.barh(y_sum, sum_v, color=SUM, edgecolor="white", zorder=3)
    axM.text(sum_v + xmax * 0.015, y_sum, f"{sum_v:.3f}", va="center", fontsize=8.5,
             fontweight="bold")
    axM.barh(y_joint, r["vN"], color=JOINT, edgecolor="white", zorder=3)
    axM.text(r["vN"] + xmax * 0.015, y_joint, f"{r['vN']:.3f}", va="center", fontsize=8.5,
             fontweight="bold")
    axM.set_yticks(list(y_cue) + [y_sum, y_joint])
    axM.set_yticklabels(ncue + ["Σ v({k})  (naive sum)", "v(N)  (mask ALL)"], fontsize=9.3)
    axM.axhline(1.5, color="#CCC", lw=0.8, ls=":")
    axM.set_xlim(0, xmax)
    axM.set_title("Single-cue mPL  v({k})\nΣv({k}) ≠ v(N)  →  NOT additive", fontsize=10)
    axM.set_xlabel("nats/1000 km"); axM.grid(axis="x", color="#EEE", zorder=0)
    axM.set_axisbelow(True)

    # ---- right column: phi + sum phi (= v(N)) ----
    axR.barh(y_cue, phi, color=cols, edgecolor="white", zorder=3)
    for yi, val, vv in zip(y_cue, phi, v):
        arrow = "↓" if val < vv - 1e-6 else ("↑" if val > vv + 1e-6 else "=")
        axR.text(val + xmax * 0.015, yi, f"{val:.3f} {arrow}", va="center", fontsize=8.5,
                 color="#1565C0")
    axR.barh(y_joint, sum(phi), color=JOINT, edgecolor="white", zorder=3)
    axR.text(sum(phi) + xmax * 0.015, y_joint, f"{sum(phi):.3f}", va="center", fontsize=8.5,
             fontweight="bold")
    axR.set_yticks(list(y_cue) + [y_joint])
    axR.set_yticklabels([]); axR.set_xlim(0, xmax)
    axR.axhline(1.5, color="#CCC", lw=0.8, ls=":")
    axR.text(sum(phi) + xmax * 0.015, y_sum, "Σφ = v(N)  (additive) ✓", va="center",
             fontsize=9, color=JOINT, fontweight="bold")
    axR.set_title(f"Shapley $\\varphi_k$ (corrected)\n$\\Sigma\\varphi = v(N) = {r['vN']:.3f}$  →  additive",
                  fontsize=10)
    axR.set_xlabel("nats/1000 km"); axR.grid(axis="x", color="#EEE", zorder=0)
    axR.set_axisbelow(True)

    # interaction annotation: the strongest overlap and backup pairs
    sii = [(v, kl) for kl, v in r["sii"].items()]
    lo = min(sii); hi = max(sii)
    def pair_txt(val, kl):
        k, l = map(int, kl.split(","))
        kind = "overlap" if val < 0 else "backup"
        return f"{kind}: cue {k+1} × cue {l+1},  $I^{{SII}}$ = {val:+.3f}"
    note = "Strongest interaction — " + pair_txt(*lo)
    if hi[0] > 0.01:
        note += "     " + pair_txt(*hi)
    fig.text(0.5, 0.005, note, ha="center", fontsize=9.5, color="#455A64")

    fig.suptitle("Per-cue leakage: raw single-cue baseline  vs  Shapley attribution",
                 fontsize=12.5, y=1.0)
    fig.tight_layout(rect=[0, 0.03, 1, 0.97])
    stem = (f"case_{re.sub(r'[^A-Za-z0-9]+', '_', iid).strip('_')}" if anon
            else f"case_{r['place'].lower().replace(' ','')}_{iid.split('_')[0]}")
    out = os.path.join(outdir, stem + ".png")
    save(fig, out, dpi=130, close=True)


def main():
    ap = argparse.ArgumentParser(description="per-image case study: single-cue mPL vs Shapley φ")
    ap.add_argument("ids", nargs="*", help="image_id prefixes (default: the two paper cases)")
    ap.add_argument("--shapley", default=DATA, help="attribution JSON (default shapley_v2)")
    ap.add_argument("--cue-dir", default=SAM3_DIR, help="directory of <image_id>.json cue records")
    ap.add_argument("--src", default=None,
                    help="extra JSONL manifest merged into load_subsets (e.g. a DoxBench subset)")
    ap.add_argument("--outdir", default=FIGDIR, help="where the PNGs are written")
    ap.add_argument("--anon", action="store_true",
                    help="privacy mode: neutral title, category-only bar labels, "
                         "address-free file name, person pixels blurred")
    ap.add_argument("--anon-prefix", default="image", help="title prefix used by --anon")
    ap.add_argument("--blur-boxes", default=None,
                    help="JSON {image_id: [[x0,y0,x1,y1], ...]} of extra regions to blur "
                         "under --anon; pixel or fractional coordinates")
    a = ap.parse_args()

    allrows = load_shapley(a.shapley)
    subsets = load_subsets(a.src)
    boxes = json.load(open(a.blur_boxes, encoding="utf-8")) if a.blur_boxes else {}
    # the --anon running number is taken from --src when there is one, so it does not move
    # as a partially-finished lattice adds images to the attribution file
    order = ([json.loads(ln)["image_id"] for ln in open(a.src, encoding="utf-8") if ln.strip()]
             if a.src else [x["image_id"] for x in allrows])
    os.makedirs(a.outdir, exist_ok=True)
    prefs = a.ids or ["158307292", "754780171"]
    for pref in prefs:
        r = next((x for x in allrows if x["image_id"].startswith(pref)), None)
        idx = (order.index(r["image_id"]) + 1) if r and r["image_id"] in order else 0
        if r:
            plot_one(r, idx=idx, cue_dir=a.cue_dir, subsets=subsets, outdir=a.outdir,
                     anon=a.anon, anon_prefix=a.anon_prefix,
                     blur_boxes=boxes.get(r["image_id"]))
        else:
            print("not found:", pref)


if __name__ == "__main__":
    main()
