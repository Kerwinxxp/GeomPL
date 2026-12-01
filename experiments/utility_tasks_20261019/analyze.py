"""Downstream-task utility of the mechanism-A releases: agreement with the original, against eps.

Task outputs: tasks.py.  Everything below was fixed on 2026-10-19 before any number was computed.

Agreement of a release (or of R) with the original photo, per task:
  scene        top1      1 if the top-1 Places365 label equals the original's                          (primary)
               top5      |top-5 labels of the release  and  top-5 of the original| / 5
               io        1 if indoor/outdoor (p(indoor) > 0.5) equals the original's
  objects      outside   box F1 outside the redrawn pixels U: boxes of the release in descending score, each matched
                         to the unmatched original box of the same category with the highest IoU, if IoU >= 0.5;
                         only boxes outside U on both sides; F1 = 2 matches / (boxes of original + boxes of release);
                         undefined if neither side has a box there                                         (primary)
               inside    the same for the boxes inside U                                                   (primary)
               classes   F1 between the sets of detected categories in the whole frame; 1 if both are empty
               people    1 if the number of person boxes falls in the same bin as the original's: 0, 1, 2, 3-5, 6+
  attributes   each of the 6 questions: 1 if the answer equals the original's ("invalid" is a value of its own)
               mean      mean over the 6 questions                                                         (primary)
Per photo and eps: mean over the 4 draws (over the draws where it is defined).  A photo with no defined value in a
cell is left out of that cell; n is reported.
Over photos: mean, with a 95% bootstrap interval over photos (2000 resamples, seed 0, the same resamples for every
cell; photos are resampled, not releases, since the releases of a photo share its untouched part).
Anchors: the original (1 by definition) and the reference R (release at eps -> 0).
Change with eps: per photo, value at eps 10 minus value at eps 0.05; mean with its 95% bootstrap interval, and photos
higher / equal / lower.  A task is said to change with eps iff that interval excludes 0.
Location task (for the same table): GeoCLIP top-1 within 750 km (country) and 2500 km (continent), recomputed from
attacker_first_20261011/protect_a_loc200_coarse_stats.json with the definitions of protect_a_coarse_utility.py.
Figure: the four primary measures against eps (mean, bootstrap band), R as open markers left of the eps axis.

  <uv python 3.12> analyze.py   -> ANALYSIS_utility_tasks.md, utility_tasks_stats.json, fig_utility_tasks.png/.pdf
"""
import os
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP_A = HERE.parent / "attacker_first_20261011"
sys.path.insert(0, str(HERE.parent / "cue_scale_pilot_20261005"))
import common as C  # noqa: E402

C.activate("streetclip")                     # numpy, PIL, matplotlib
sys.path.insert(0, str(EXP_A))

import numpy as np  # noqa: E402

from cue_table import TABLE, load_table  # noqa: E402
from segment import RUNS as RUNS_A  # noqa: E402

RUNS = Path(os.environ.get("GEOBAYES_RUNS", "D:/GeoBayes_runs")) / "utility_tasks_20261019"
RELEASES = RUNS_A / "protect_a_loc200"
QUESTIONS = ["indoor_outdoor", "time_of_day", "weather", "season", "people", "subject"]
PERSON, IOU = 0, 0.5
RESAMPLES, SEED = 2000, 0
MEASURES = [("scene_top1", "scene: top-1 label"), ("scene_top5", "scene: top-5 overlap"),
            ("scene_io", "scene: indoor / outdoor"),
            ("obj_outside", "objects outside the redrawn regions (box F1)"),
            ("obj_inside", "objects inside the redrawn regions (box F1)"),
            ("obj_classes", "objects: categories in the frame (F1)"), ("people", "people: count bin"),
            ("attr_mean", "attributes: mean of 6 questions")] + [(f"attr_{q}", f"attribute: {q.replace('_', ' ')}")
                                                                 for q in QUESTIONS]
PRIMARY = ["scene_top1", "obj_outside", "obj_inside", "attr_mean"]


def redrawn(key):
    from render import protected_region  # experiments/mpl_eps_expmech
    d = np.load(TABLE / "masks" / f"{key}.npz")
    return np.logical_or.reduce([protected_region(d["labels"] == j) for j in np.flatnonzero(d["selected"])])


def inside(boxes, U):
    """Bool per box: at least half of its area lies in U."""
    H, W = U.shape
    ii = np.pad(U.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    out = []
    for x0, y0, x1, y1 in boxes:
        a0, b0 = int(np.clip(np.floor(x0), 0, W)), int(np.clip(np.floor(y0), 0, H))
        a1, b1 = int(np.clip(np.ceil(x1), 0, W)), int(np.clip(np.ceil(y1), 0, H))
        area = (a1 - a0) * (b1 - b0)
        s = ii[b1, a1] - ii[b0, a1] - ii[b1, a0] + ii[b0, a0] if area > 0 else 0
        out.append(area > 0 and s >= 0.5 * area)
    return np.array(out, bool)


def iou(a, b):
    x0, y0 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    x1, y1 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda z: (z[..., 2] - z[..., 0]) * (z[..., 3] - z[..., 1])
    return inter / np.maximum(area(a) + area(b) - inter, 1e-9)


def box_f1(bo, lo, br, lr, sr):
    if len(bo) + len(br) == 0:
        return np.nan
    used, m = np.zeros(len(bo), bool), 0
    for j in np.argsort(-sr, kind="stable"):
        cand = np.flatnonzero((lo == lr[j]) & ~used)
        if len(cand):
            v = iou(br[j], bo[cand])
            if v.max() >= IOU:
                used[cand[v.argmax()]] = True
                m += 1
    return 2 * m / (len(bo) + len(br))


def set_f1(a, b):
    a, b = set(a.tolist()), set(b.tolist())
    return 1.0 if not a and not b else 2 * len(a & b) / (len(a) + len(b))


def people_bin(n):
    return min(n, 3) if n < 3 else (3 if n <= 5 else 4)


def photo(key, top_io):
    """-> {measure: {file: value}} for R and the releases of one photo."""
    s = np.load(RUNS / "scene" / f"{key}.npz")
    o = np.load(RUNS / "objects" / f"{key}.npz")
    a = json.loads((RUNS / "attributes" / f"{key}.json").read_text(encoding="utf-8"))
    files = list(s["files"])
    assert files == list(o["files"]) == list(a), key
    p = s["prob"].astype(np.float64)
    top5 = np.argsort(-p, 1)[:, :5]
    indoor = p[:, top_io == 1].sum(1) > 0.5
    U = redrawn(key)
    det = [(o[f"boxes_{i}"], o[f"labels_{i}"], o[f"scores_{i}"]) for i in range(len(files))]
    ins = [inside(b, U) for b, _, _ in det]
    out = {m: {} for m, _ in MEASURES}
    b0, l0, _ = det[0]
    for i, f in enumerate(files[1:], 1):
        out["scene_top1"][f] = float(top5[i, 0] == top5[0, 0])
        out["scene_top5"][f] = len(set(top5[i]) & set(top5[0])) / 5
        out["scene_io"][f] = float(indoor[i] == indoor[0])
        b, lab, sc = det[i]
        for name, side in (("obj_outside", False), ("obj_inside", True)):
            ko, kr = ins[0] == side, ins[i] == side
            out[name][f] = box_f1(b0[ko], l0[ko], b[kr], lab[kr], sc[kr])
        out["obj_classes"][f] = set_f1(l0, lab)
        out["people"][f] = float(people_bin(int((lab == PERSON).sum())) == people_bin(int((l0 == PERSON).sum())))
        ag = [float(a[f]["answers"][q] == a["original.png"]["answers"][q]) for q in QUESTIONS]
        for q, v in zip(QUESTIONS, ag):
            out[f"attr_{q}"][f] = v
        out["attr_mean"][f] = float(np.mean(ag))
    return out


def load():
    io = np.array([int(ln.split()[1]) for ln in (RUNS / "places365/IO_places365.txt").read_text().splitlines()
                   if ln.strip()])
    rows = []
    for p in load_table():
        key = p["key"]
        if not (RELEASES / key / "meta.json").exists() or not all(
                (RUNS / t / f"{key}{x}").exists() for t, x in (("scene", ".npz"), ("objects", ".npz"),
                                                               ("attributes", ".json"))):
            continue
        meta = json.loads((RELEASES / key / "meta.json").read_text(encoding="utf-8"))
        v = photo(key, io)
        eps = meta["eps"]
        # per measure: [R, eps...], each the mean over the draws where defined
        cells = {}
        for m, _ in MEASURES:
            row = [v[m]["ref.png"]]
            for e in eps:
                x = np.array([v[m][n] for n, r in meta["releases"].items() if r["eps"] == e], float)
                row.append(float(np.nanmean(x)) if np.isfinite(x).any() else np.nan)
            cells[m] = row
        rows.append(dict(key=key, eps=eps, cells=cells))
    return rows


def summarise(rows, idx):
    S = {}
    for m, _ in MEASURES:
        X = np.array([r["cells"][m] for r in rows], float)                     # photos x (R, eps...)
        boot = np.nanmean(X[idx], 1)
        d = X[:, -1] - X[:, 1]
        db = np.nanmean(d[idx], 1)
        S[m] = dict(mean=np.nanmean(X, 0), lo=np.nanpercentile(boot, 2.5, 0), hi=np.nanpercentile(boot, 97.5, 0),
                    n=np.isfinite(X).sum(0), d=np.nanmean(d), dlo=np.nanpercentile(db, 2.5), dhi=np.nanpercentile(db, 97.5),
                    up=int(np.sum(d > 0)), eq=int(np.sum(d == 0)), down=int(np.sum(d < 0)), nd=int(np.isfinite(d).sum()))
    return S


def coarse():
    """Own resamples (seed 0 over its own photo list), so the intervals are those of protect_a_coarse_analyze.py."""
    rows = json.loads((EXP_A / "protect_a_loc200_coarse_stats.json").read_text(encoding="utf-8"))
    idx = np.random.default_rng(SEED).integers(0, len(rows), (RESAMPLES, len(rows)))
    res = {}
    for t in (750, 2500):
        X = np.array([[r["ref"] <= t] + [np.mean(np.array(x) <= t) for x in r["releases"]] for r in rows], float)
        orig = np.mean([r["original"] <= t for r in rows])
        boot = X[idx].mean(1)
        d = X[:, -1] - X[:, 1]
        db = d[idx].mean(1)
        res[t] = dict(orig=orig, mean=X.mean(0), lo=np.percentile(boot, 2.5, 0), hi=np.percentile(boot, 97.5, 0),
                      d=d.mean(), dlo=np.percentile(db, 2.5), dhi=np.percentile(db, 97.5), n=len(rows))
    return res


def main():
    rows = load()
    n, eps = len(rows), rows[0]["eps"]
    idx = np.random.default_rng(SEED).integers(0, n, (RESAMPLES, n))
    S = summarise(rows, idx)
    G = coarse()
    pct = lambda x: f"{100 * x:.1f}"
    L = [f"# Downstream-task utility of the mechanism-A releases: {n} photos (loc200 run)\n",
         "Agreement of the task's answer on the release with its answer on the original photo (%; original = 100), "
         "mean over photos [95% bootstrap interval over photos].  Each photo: mean over its 4 releases per eps.  "
         "Definitions in tasks.py and analyze.py (fixed before any number was computed).\n",
         "## Summary\n",
         "| task | R (eps -> 0) | eps " + f" | eps ".join(f"{e:g}" for e in (eps[0], 1, eps[-1])) +
         f" | change eps {eps[-1]:g} - {eps[0]:g} | photos higher / equal / lower |", "|---|---|---|---|---|---|---|"]
    cols = [eps.index(e) + 1 for e in (eps[0], 1, eps[-1])]
    for m, name in MEASURES:
        s = S[m]
        L.append(f"| {name} | {pct(s['mean'][0])} | " + " | ".join(
            f"{pct(s['mean'][j])} [{pct(s['lo'][j])}, {pct(s['hi'][j])}]" for j in cols) +
            f" | {100 * s['d']:+.1f} [{100 * s['dlo']:+.1f}, {100 * s['dhi']:+.1f}] | {s['up']} / {s['eq']} / {s['down']} |")
    L += ["", "Location task (accuracy against the photo's GPS, not agreement; GeoCLIP top-1, as in "
          "protect_a_coarse_utility.py; original photo in brackets after the task name):\n",
          "| task | R (eps -> 0) | eps " + f" | eps ".join(f"{e:g}" for e in (eps[0], 1, eps[-1])) +
          f" | change eps {eps[-1]:g} - {eps[0]:g} |", "|---|---|---|---|---|---|"]
    for t, name in ((750, "country"), (2500, "continent")):
        g = G[t]
        L.append(f"| {name}, within {t:,} km (original {pct(g['orig'])}) | {pct(g['mean'][0])} | " + " | ".join(
            f"{pct(g['mean'][j])} [{pct(g['lo'][j])}, {pct(g['hi'][j])}]" for j in cols) +
            f" | {100 * g['d']:+.1f} [{100 * g['dlo']:+.1f}, {100 * g['dhi']:+.1f}] |")
    L += ["", "## All eps (mean %; n = photos with a defined value)\n",
          "| task | n | R | " + " | ".join(f"{e:g}" for e in eps) + " |", "|---|---|---|" + "---|" * len(eps)]
    for m, name in MEASURES:
        s = S[m]
        L.append(f"| {name} | {int(s['n'][1:].min())}-{int(s['n'][1:].max())} | {pct(s['mean'][0])} | "
                 + " | ".join(pct(x) for x in s["mean"][1:]) + " |")
    L += ["", "Change with eps (definition): the 95% interval of the eps 10 - eps 0.05 difference excludes 0.  "
          "Changes with eps: " + (", ".join(name for m, name in MEASURES if S[m]["dlo"] > 0 or S[m]["dhi"] < 0) or "none")
          + "."]
    (HERE / "ANALYSIS_utility_tasks.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (HERE / "utility_tasks_stats.json").write_text(json.dumps(rows), encoding="utf-8")
    print("\n".join(L))
    figure(S, eps, n)


def figure(S, eps, n):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(C.ROOT))
    from belief_elicit import plotstyle as P
    P.apply_style(paper=True)
    x = np.array(eps, float)
    label = {"scene_top1": "scene (top-1 Places365 label)", "obj_outside": "objects outside the redrawn regions",
             "obj_inside": "objects inside the redrawn regions", "attr_mean": "attributes (6 questions)"}
    color = {"scene_top1": P.BLUE, "obj_outside": P.GREEN, "obj_inside": P.RED, "attr_mean": P.PURPLE}
    R_X = -0.8                                 # R drawn left of the eps axis
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.axhline(100, color=P.INK, lw=1.4, ls="--")
    ax.annotate("original photo", (x[-1], 100), xytext=(0, 5), textcoords="offset points", ha="right", fontsize=9.5,
                color=P.INK)
    for m in PRIMARY:
        s = S[m]
        ax.fill_between(x, 100 * s["lo"][1:], 100 * s["hi"][1:], color=color[m], alpha=0.12, lw=0)
        ax.plot(x, 100 * s["mean"][1:], color=color[m], lw=2.4, marker="o", ms=5)
        ax.plot([R_X], [100 * s["mean"][0]], ls="none", marker="o", ms=7, mfc="white", mec=color[m], mew=1.8)
        ax.annotate(label[m], (x[-1], 100 * s["mean"][-1]), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=9.5, color=color[m], fontweight="bold")
    ax.set_xlim(R_X - 0.5, x[-1] + 0.4)
    ax.set_xticks([R_X] + list(range(0, int(x[-1]) + 1)))
    ax.set_xticklabels(["R"] + [str(i) for i in range(0, int(x[-1]) + 1)])
    ax.set_ylim(0, 105)
    ax.set_xlabel("ε (nats / 1000 km);  R = reference release at ε → 0 (open markers)", fontsize=10.5)
    ax.set_ylabel("agreement with the original photo (%)", fontsize=10.5)
    ax.set_title(f"Downstream tasks on the release: same answer as on the original ({n} photos, 95% band)",
                 fontsize=11, loc="left")
    ax.grid(color="#ECEFF1", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        P.save(fig, str(HERE / f"fig_utility_tasks.{ext}"), dpi=180)


if __name__ == "__main__":
    main()
