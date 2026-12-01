"""Does cue extraction localise the attacker's evidence better than random masking of the same area?

For each image with a v2 record:
  v2 curve   cues added one at a time in the order GPT-4o listed them (round 0 first, then the residual
             rounds); after each cue that adds >= 1% of the frame, the dilated cumulative union is grayed
  old curve  the same for the original extraction's maskable cues (cue_extract/results_sam3 order)
  random     for every v2 state, 48 px blocks drawn at random until the same coverage is reached
Each state is scored by GeoRanker and StreetCLIP. Retained share = evidence(state) / evidence(original),
evidence = log p(true) - log p_blank(true), for images whose original evidence exceeds 0.5 nats.
Curves are interpolated on a coverage grid (share 1 at coverage 0) and summarised by the median.

Output: RUNS/extract_v2/curve_states.json, curve_scores_<attacker>.jsonl;
        results/extract_v2_curve_<set>.{json,md,png}
Run:  <py3.12> experiments/mpl_eps_expmech/extract_v2_curve.py --step score_georanker --set pilot
      <py3.12> experiments/mpl_eps_expmech/extract_v2_curve.py --step score_streetclip --set pilot
      python   experiments/mpl_eps_expmech/extract_v2_curve.py --step analyse --set pilot
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import runtime  # noqa: E402

OUT = runtime.RUNS / "extract_v2"
RESULTS = HERE / "results"
MIN_STEP = 0.01
BLOCK = 48
GRID = [round(0.05 * i, 2) for i in range(0, 20)]


def cue_sequences(rec):
    """-> {'v2': [raw masks in order], 'old': [...]} (one mask per cue)."""
    import numpy as np
    from cue_extract.common import cue_masks
    from cue_extract.rle import rle_to_mask
    import data
    v2 = json.loads((OUT / "cues" / (Path(rec["image_id"]).stem + ".json")).read_text(encoding="utf-8"))
    W, H = v2["image_size"]
    seq_v2 = []
    for c in sorted(v2["clues"], key=lambda c: c["round"]):         # stable: keeps GPT-4o order within a round
        if c["instances"]:
            m = np.zeros((H, W), bool)
            for i in c["instances"]:
                m |= rle_to_mask(i["mask_rle"])
            seq_v2.append(m)
    got = cue_masks(str(data.SAM3 / (rec["image_id"] + ".json")))
    return {"v2": seq_v2, "old": list(got[2]) if got else []}


def random_mask(shape, coverage, seed):
    import numpy as np
    H, W = shape
    gy, gx = -(-H // BLOCK), -(-W // BLOCK)
    order = np.random.default_rng(seed).permutation(gy * gx)
    m = np.zeros((H, W), bool)
    for k in order:
        if m.mean() >= coverage:
            break
        y, x = divmod(int(k), gx)
        m[y * BLOCK:(y + 1) * BLOCK, x * BLOCK:(x + 1) * BLOCK] = True
    return m


def states(rec):
    """-> list of (key suffix, method, coverage, gray mask) for one image."""
    from render import protected_region
    seqs = cue_sequences(rec)
    out = []
    for method in ("v2", "old"):
        cum, last = None, 0.0
        for m in seqs[method]:
            cum = m.copy() if cum is None else (cum | m)
            prot = protected_region(cum)
            cov = float(prot.mean())
            if cov - last < MIN_STEP:
                continue
            last = cov
            i = sum(1 for s in out if s[1] == method)
            out.append((f"{method}cum{i}", method, cov, prot))
            if method == "v2":
                seed = int(hashlib.sha256(f"{rec['image_id']}|{i}".encode()).hexdigest()[:8], 16)
                out.append((f"rand{i}", "random", cov, random_mask(prot.shape, cov, seed)))
    return out


def image_set(which):
    from extract_v2 import image_set as base
    return [r for r in base(which) if (OUT / "cues" / (Path(r["image_id"]).stem + ".json")).exists()]


def score(which, attacker):
    import numpy as np
    from PIL import Image
    import data
    from render import GRAY
    gallery = data.load_gallery()
    if attacker == "georanker":
        from georanker_fast import score_gallery
        fn = lambda im: score_gallery(im, gallery)  # noqa: E731
    else:
        from score_streetclip import StreetClip
        fn = StreetClip([g["label"] for g in gallery]).logits
    meta_path = OUT / "curve_states.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    path = OUT / f"curve_scores_{attacker}.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(l)["key"] for l in path.read_text(encoding="utf-8").splitlines()}
    with path.open("a", encoding="utf-8") as fh:
        for rec in image_set(which):
            stem = Path(rec["image_id"]).stem
            if stem in meta and all(f"{stem}|{k}" in done for k in meta[stem]):
                continue
            arr = np.asarray(data.load_image(rec))
            st = states(rec)
            meta[stem] = {k: dict(method=m, coverage=c) for k, m, c, _ in st}
            for k, _, _, mask in st:
                if f"{stem}|{k}" in done:
                    continue
                a = arr.copy()
                a[mask] = GRAY
                fh.write(json.dumps(dict(key=f"{stem}|{k}", rewards=fn(Image.fromarray(a)))) + "\n")
                fh.flush()
            meta_path.write_text(json.dumps(meta), encoding="utf-8")


def analyse(which):
    import numpy as np
    sys.path.insert(0, str(runtime.ROOT))
    import data
    meta = json.loads((OUT / "curve_states.json").read_text(encoding="utf-8"))
    recs = image_set(which)
    res, lines = {}, [f"# Evidence retained vs masked area ({which})", "",
                      "Median over images (original evidence > 0.5 nats) of the retained share of true-city evidence, "
                      "interpolated at each coverage; n = images whose curve reaches that coverage.", ""]
    for att in ("georanker", "streetclip"):
        base, sc = {}, {}
        for l in (OUT / f"scores_{att}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            base[r["key"]] = data.merge_logprobs(data.rewards_to_logprobs(r["rewards"]))
        p = OUT / f"curve_scores_{att}.jsonl"
        if not p.exists():
            continue
        for l in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            sc[r["key"]] = data.merge_logprobs(data.rewards_to_logprobs(r["rewards"]))
        curves = {"v2": [], "old": [], "random": []}
        for rec in recs:
            stem, L = Path(rec["image_id"]).stem, rec["gt_cluster"]
            if f"{stem}|original" not in base or stem not in meta:
                continue
            b = base[f"{stem}|blank"][L]
            e0 = base[f"{stem}|original"][L] - b
            if e0 <= 0.5:
                continue
            for method in curves:
                pts = sorted((v["coverage"], (sc[f"{stem}|{k}"][L] - b) / e0) for k, v in meta[stem].items()
                             if v["method"] == method and f"{stem}|{k}" in sc)
                if not pts:
                    continue
                xs, ys = [0.0] + [p[0] for p in pts], [1.0] + [p[1] for p in pts]
                curves[method].append([float(np.interp(g, xs, ys)) if g <= xs[-1] else np.nan for g in GRID])
        res[att] = {}
        lines += [f"## {att}", "", "| coverage | " + " | ".join(f"{m} (n)" for m in curves) + " |",
                  "|---|" + "---|" * len(curves)]
        for m, v in curves.items():
            v = np.array(v, float)
            res[att][m] = dict(median=np.nanmedian(v, 0).tolist() if len(v) else [],
                               n=(~np.isnan(v)).sum(0).tolist() if len(v) else [])
        for gi, gv in enumerate(GRID):
            if gi % 2:
                continue
            cells = []
            for m in curves:
                r = res[att][m]
                cells.append(f"{r['median'][gi]:.0%} ({r['n'][gi]})" if r["median"] and r["n"][gi] else "-")
            lines.append(f"| {gv:.2f} | " + " | ".join(cells) + " |")
        lines.append("")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"extract_v2_curve_{which}.json").write_text(json.dumps(dict(grid=GRID, curves=res)), encoding="utf-8")
    (RESULTS / f"extract_v2_curve_{which}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    plot(res, RESULTS / f"extract_v2_curve_{which}.png")


def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    colors = {"v2": "#2a78d6", "old": "#eb6834", "random": "#6b6a64"}
    names = {"v2": "v2 cues (GPT-4o order)", "old": "original extraction", "random": "random blocks, same area"}
    fig, axes = plt.subplots(1, len(res), figsize=(5.2 * len(res), 3.8), squeeze=False)
    for ax, (att, r) in zip(axes[0], res.items()):
        for m, v in r.items():
            if not v["median"]:
                continue
            y = np.array(v["median"], float)
            n = np.array(v["n"])
            y[n < 3] = np.nan
            ax.plot(GRID, y, color=colors[m], lw=2, ls="--" if m == "random" else "-", label=names[m])
        ax.axhline(0, color="#e4e3dd", lw=1)
        ax.set_ylim(-0.2, 1.1)
        ax.set_title(f"{att}: true-city evidence retained", fontsize=9, loc="left")
        ax.set_xlabel("masked share of the image", fontsize=8)
        ax.set_ylabel("share of original evidence", fontsize=8)
        ax.grid(True, color="#e4e3dd", lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["score_georanker", "score_streetclip", "analyse"], required=True)
    ap.add_argument("--set", choices=["pilot", "all"], default="pilot")
    args = ap.parse_args()
    if args.step == "analyse":
        analyse(args.set)
        return
    runtime.activate("georanker" if args.step == "score_georanker" else "streetclip")
    score(args.set, args.step.split("_")[1])


if __name__ == "__main__":
    main()
