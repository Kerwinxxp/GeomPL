"""The two reference releases next to mechanism A, for every utility measure (references.py; 2026-10-20).

Fixed before any number was computed:
  columns      gray-out | R | release at eps 0.05, 1, 10 | JPEG 90.  The release columns are the per-photo values of the
               main analyses (mean over the 4 releases), read from their stats files; the references have one image
               per photo.
  agreement    tasks: as analyze_tasks.py, against the original's output stored by the main run.
  summary      as each measure's own analysis: tasks and geotag mean over photos with 95% bootstrap interval
               (2000 resamples, seed 0); content (CLIP, PSNR, LPIPS, captions) median over photos with quartiles.
  comparison   per photo, release minus gray-out, at eps 0.05 and at eps 10; mean over photos with its 95% bootstrap
               interval (photos where either side is undefined are left out).  For LPIPS lower is closer to the
               original, for every other measure higher is.
  check        the original run again next to the references: share of photos whose output equals the stored one
               (scene top-1, object boxes, the 6 answers, the geotag prediction).
Figure: one panel per measure, the six columns as categories (release columns joined by a line).

  <uv python 3.12> analyze_references.py   -> ANALYSIS_references.md, references_stats.json, fig_references.png/.pdf
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
import analyze_tasks as A  # noqa: E402  (activates streetclip)
import plot_all_utility as PA  # noqa: E402

import numpy as np  # noqa: E402

REF = A.RUNS / "references"
NAMES = ["original.png", "jpeg90.jpg", "gray.png"]
COLS = ["gray-out", "R", "ε 0.05", "ε 1", "ε 10", "JPEG 90"]


def task_values(key, io):
    """-> {measure: [check, jpeg90, gray]} agreement with the stored original output; and the check flags."""
    s0 = np.load(A.RUNS / "scene" / f"{key}.npz")["prob"].astype(np.float64)[0]
    o0 = np.load(A.RUNS / "objects" / f"{key}.npz")
    a0 = json.loads((A.RUNS / "attributes" / f"{key}.json").read_text(encoding="utf-8"))["original.png"]["answers"]
    s = np.load(REF / "scene" / f"{key}.npz")
    o = np.load(REF / "objects" / f"{key}.npz")
    a = json.loads((REF / "attributes" / f"{key}.json").read_text(encoding="utf-8"))
    assert list(s["files"]) == list(o["files"]) == list(a) == NAMES, key
    p = s["prob"].astype(np.float64)
    t5_0, t5 = np.argsort(-s0)[:5], np.argsort(-p, 1)[:, :5]
    in0 = s0[io == 1].sum() > 0.5
    U = A.redrawn(key)
    b0, l0 = o0["boxes_0"], o0["labels_0"]
    ins0 = A.inside(b0, U)
    out = {m: [] for m, _ in A.MEASURES}
    for i in range(len(NAMES)):
        out["scene_top1"].append(float(t5[i, 0] == t5_0[0]))
        out["scene_top5"].append(len(set(t5[i]) & set(t5_0)) / 5)
        out["scene_io"].append(float((p[i, io == 1].sum() > 0.5) == in0))
        b, lab, sc = o[f"boxes_{i}"], o[f"labels_{i}"], o[f"scores_{i}"]
        ins = A.inside(b, U)
        for name, side in (("obj_outside", False), ("obj_inside", True)):
            out[name].append(A.box_f1(b0[ins0 == side], l0[ins0 == side], b[ins == side], lab[ins == side], sc[ins == side]))
        out["obj_classes"].append(A.set_f1(l0, lab))
        out["people"].append(float(A.people_bin(int((lab == A.PERSON).sum())) == A.people_bin(int((l0 == A.PERSON).sum()))))
        ag = [float(a[NAMES[i]]["answers"][q] == a0[q]) for q in A.QUESTIONS]
        for q, v in zip(A.QUESTIONS, ag):
            out[f"attr_{q}"].append(v)
        out["attr_mean"].append(float(np.mean(ag)))
    check = dict(scene=bool(t5[0, 0] == t5_0[0]),
                 objects=bool(len(o["boxes_0"]) == len(b0) and np.allclose(o["boxes_0"], b0, atol=1e-3)
                              and np.array_equal(o["labels_0"], l0)),
                 attributes=all(a["original.png"]["answers"][q] == a0[q] for q in A.QUESTIONS))
    return out, check


def load():
    io = np.array([int(ln.split()[1]) for ln in (A.RUNS / "places365/IO_places365.txt").read_text().splitlines()
                   if ln.strip()])
    tasks = {r["key"]: r for r in json.loads((HERE / "utility_tasks_stats.json").read_text(encoding="utf-8"))}
    ut = {r["key"]: r for r in PA.stats("utility")}
    ct = {r["key"]: r for r in PA.stats("content")}
    co = {r["key"]: r for r in PA.stats("coarse")}
    eps = next(iter(tasks.values()))["eps"]
    cols = [eps.index(e) for e in (0.05, 1, 10)]
    M, checks = {}, []                        # measure -> photos x 6 columns

    def put(m, row):
        M.setdefault(m, []).append(row)
    for key in tasks:
        tv, chk = task_values(key, io)
        for m, _ in A.MEASURES:
            c = tasks[key]["cells"][m]
            put(m, [tv[m][2], c[0]] + [c[1 + j] for j in cols] + [tv[m][1]])
        clip = np.load(REF / "clip" / f"{key}.npz")
        for k in ("whole", "regions"):
            put(f"clip_{k}", [clip[k][2], ut[key][f"{k}_ref"]] + [ut[key][k][j] for j in cols] + [clip[k][1]])
        cn = np.load(REF / "content" / f"{key}.npz")
        sc = json.loads((REF / "captions" / f"{key}_scores.json").read_text(encoding="utf-8"))
        for k in ("psnr_whole", "psnr_regions", "lpips_whole", "lpips_regions", "bertscore_f1", "rougeL_f1"):
            ref = [cn[k][2], cn[k][1]] if k in cn.files else [sc["gray.png"][k], sc["jpeg90.jpg"][k]]
            put(k, [ref[0], ct[key][f"{k}_ref"]] + [ct[key][k][j] for j in cols] + [ref[1]])
        g = np.load(REF / "coarse" / f"{key}.npz")
        stored = co[key]["original"]
        chk["geotag"] = bool(abs(g["err_km"][0] - stored) < 1e-6)
        for t in (750, 2500):
            put(f"geo_{t}", [float(g["err_km"][2] <= t), float(co[key]["ref"] <= t)]
                + [float(np.mean(np.array(co[key]["releases"][j]) <= t)) for j in cols] + [float(g["err_km"][1] <= t)])
        checks.append(chk)
    return {m: np.array(v, float) for m, v in M.items()}, checks


SPEC = ([("geo_750", "country geotag: within 750 km (%)", "mean"), ("geo_2500", "continent geotag: within 2,500 km (%)", "mean"),
         ("clip_whole", "CLIP similarity, whole frame", "median"), ("clip_regions", "CLIP similarity, redrawn regions", "median"),
         ("psnr_whole", "PSNR, whole frame (dB)", "median"), ("psnr_regions", "PSNR, redrawn regions (dB)", "median"),
         ("lpips_whole", "LPIPS, whole frame (lower = closer)", "median"),
         ("lpips_regions", "LPIPS, redrawn regions (lower = closer)", "median"),
         ("bertscore_f1", "caption BERTScore F1", "median"), ("rougeL_f1", "caption ROUGE-L F1", "median")]
        + [(m, name + " (%)", "mean") for m, name in A.MEASURES])
SECTIONS = [("Location utility", ["geo_750", "geo_2500"]),
            ("Content similarity to the original", ["clip_whole", "clip_regions", "psnr_whole", "psnr_regions",
                                                    "lpips_whole", "lpips_regions", "bertscore_f1", "rougeL_f1"]),
            ("Downstream tasks: same answer as on the original (%)",
             ["scene_top1", "scene_top5", "scene_io", "obj_outside", "obj_inside", "obj_classes", "people"]),
            ("Attribute questions (Qwen2-VL): same answer as on the original (%)",
             ["attr_indoor_outdoor", "attr_time_of_day", "attr_weather", "attr_season", "attr_people", "attr_subject",
              "attr_mean"])]


def summarise(M):
    n = len(next(iter(M.values())))
    idx = PA.boot_idx(n)
    S = {}
    for m, name, kind in SPEC:
        X = M[m] * (100 if kind == "mean" else 1)
        if kind == "mean":
            b = np.nanmean(X[idx], 1)
            mid, lo, hi = np.nanmean(X, 0), np.nanpercentile(b, 2.5, 0), np.nanpercentile(b, 97.5, 0)
        else:
            mid, lo, hi = np.nanmedian(X, 0), np.nanpercentile(X, 25, 0), np.nanpercentile(X, 75, 0)
        cmp = []
        for j in (2, 4):                      # eps 0.05, eps 10 minus gray-out
            d = X[:, j] - X[:, 0]
            d = d[np.isfinite(d)]
            bd = d[PA.boot_idx(len(d))].mean(1)
            cmp.append((d.mean(), np.percentile(bd, 2.5), np.percentile(bd, 97.5)))
        S[m] = dict(name=name, kind=kind, mid=mid, lo=lo, hi=hi, cmp=cmp, n=np.isfinite(X).sum(0))
    return S


def main():
    M, checks = load()
    S = summarise(M)
    n = len(checks)
    fmt = lambda v, d: f"{v:,.{d}f}"
    L = [f"# Utility of mechanism A next to two references: {n} photos (loc200 run)\n",
         "gray-out = the redrawn pixels set to gray (the sensitive regions removed instead of redrawn); JPEG 90 = the "
         "original recompressed (photo essentially unchanged).  Tasks and geotag: mean [95% bootstrap interval]; "
         "content: median [quartiles].  Last two columns: per photo, release minus gray-out, mean [95% bootstrap "
         "interval].  Definitions in references.py and analyze_references.py.\n",
         "| measure | " + " | ".join(COLS) + " | ε 0.05 − gray-out | ε 10 − gray-out |", "|---|" + "---|" * 8]
    for title, ms in SECTIONS:
        L.append(f"| **{title}** |" + " |" * 8)
        for m in ms:
            s = S[m]
            d = 1 if s["kind"] == "mean" or abs(s["mid"][2]) >= 3 else 3
            cells = [f"{fmt(s['mid'][j], d)} [{fmt(s['lo'][j], d)}, {fmt(s['hi'][j], d)}]" for j in range(6)]
            cmp = [f"{c[0]:+.{d}f} [{c[1]:+.{d}f}, {c[2]:+.{d}f}]" for c in s["cmp"]]
            L.append(f"| {s['name']} | " + " | ".join(cells + cmp) + " |")
    L += ["", "Check, the original run again next to the references (photos whose output equals the stored one): "
          + ", ".join(f"{k} {sum(c[k] for c in checks)}/{n}" for k in ("scene", "objects", "attributes", "geotag")) + "."]
    (HERE / "ANALYSIS_references.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (HERE / "references_stats.json").write_text(json.dumps({m: v.tolist() for m, v in M.items()}), encoding="utf-8")
    print("\n".join(L))
    figure(S)


def figure(S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plotstyle as P
    P.apply_style(paper=True)
    colors = [P.BLUE, P.ORANGE, P.GREEN, P.PURPLE]
    ncol, ROW, HEAD = 4, 3.1, 0.9
    nrows = [int(np.ceil(len(ms) / ncol)) for _, ms in SECTIONS]
    heights = [r * ROW + HEAD for r in nrows]
    fig = plt.figure(figsize=(15, sum(heights) + 0.4))
    subs = fig.subfigures(len(SECTIONS), 1, height_ratios=heights)
    x = np.arange(6)
    for sf, (title, ms), nr, col, h in zip(subs, SECTIONS, nrows, colors, heights):
        sf.suptitle(title, x=0.01, y=1 - 0.12 / h, ha="left", va="top", fontsize=13, fontweight="bold", color=col)
        axs = sf.subplots(nr, ncol, squeeze=False,
                          gridspec_kw=dict(top=1 - HEAD / h, bottom=0.5 / h, left=0.05, right=0.985,
                                           hspace=1.0 / (ROW - 1.0), wspace=0.3)).ravel()
        for ax in axs[len(ms):]:
            ax.set_visible(False)
        for ax, m in zip(axs, ms):
            s = S[m]
            c = ["#455A64", col, col, col, col, P.INK]
            for j in range(6):
                ax.errorbar(x[j], s["mid"][j], yerr=[[s["mid"][j] - s["lo"][j]], [s["hi"][j] - s["mid"][j]]], fmt="o",
                            color=c[j], ms=6, mfc="white" if j == 1 else c[j], mew=1.6, capsize=3, lw=1.4)
            ax.plot(x[2:5], s["mid"][2:5], color=col, lw=1.8)
            ax.set_xticks(x)
            ax.set_xticklabels(["gray-\nout", "R", "ε\n0.05", "ε\n1", "ε\n10", "JPEG\n90"], fontsize=8)
            ax.tick_params(axis="y", labelsize=8.5)
            ax.set_xlim(-0.5, 5.5)
            ax.grid(axis="y", color="#ECEFF1", lw=0.6)
            ax.set_axisbelow(True)
            ax.set_title(s["name"], fontsize=9.5, loc="left", pad=15)
            d = 1 if s["kind"] == "mean" or abs(s["mid"][2]) >= 3 else 3
            dm, dlo, dhi = s["cmp"][0]
            moves = dlo > 0 or dhi < 0
            ax.text(0, 1.015, f"ε 0.05 − gray-out: {dm:+.{d}f} [{dlo:+.{d}f}, {dhi:+.{d}f}]", transform=ax.transAxes,
                    fontsize=8.2, va="bottom", color=P.RED if moves else "#78909C",
                    fontweight="bold" if moves else "normal")
            ax.text(1, 0.02, "mean, 95% bootstrap" if s["kind"] == "mean" else "median, quartiles",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="#90A4AE")
    fig.text(0.01, 0.0, "gray-out: the redrawn pixels set to gray (regions removed); R: release at ε → 0; JPEG 90: the "
             "original recompressed.  Line under each title: per photo, release at ε 0.05 minus gray-out, mean "
             "[95% bootstrap interval]; red = excludes 0.  200 photos.", fontsize=9, color="#546E7A", ha="left",
             va="bottom")
    for ext in ("png", "pdf"):
        P.save(fig, str(HERE / f"fig_references.{ext}"), dpi=150)


if __name__ == "__main__":
    main()
