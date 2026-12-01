"""Example photos of the cue table: cue_extract/cue_table_v1/fig_examples.png/.pdf.

Each photo shows its three measured LLM cues: kept in the table (solid blue) or dropped (dashed
orange), numbered as in the list under the photo.  Per cue: scales passed out of 8, share of the
frame, and evidence density relative to the photo's average (median over the scales).

  python plot_cue_table_examples.py [key ...]     default: the first photos, in plan order, with
                                                 3, 2, 2, 1, 1, 0 cues in the table
  python plot_cue_table_examples.py --random 6 --seed 0 --name fig_examples_random [--exclude key ...]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

C.activate("streetclip")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from belief_elicit import plotstyle as S  # noqa: E402

OUT = C.ROOT / "cue_extract/cue_table_v1"
KEPT, DROP = S.BLUE, S.ORANGE


def default_keys(photos):
    keys, want = [], [3, 2, 2, 1, 1, 0]
    for p in photos:
        n = sum(c["selected"] for c in p["cues"])
        if n in want:
            want.remove(n)
            keys.append(p["key"])
    return sorted(keys, key=lambda k: -sum(c["selected"] for c in next(p for p in photos if p["key"] == k)["cues"]))


def density(c, photo):
    tot = np.array(list(photo["photo_evidence_nats"].values()))
    ev = np.array(list(c["evidence_nats"].values()))
    ok = tot > 0
    return float(np.median(ev[ok] / c["area"] / tot[ok]))


def main():
    photos = json.loads((OUT / "cue_table.json").read_text(encoding="utf-8"))["photos"]
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="*")
    ap.add_argument("--random", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--name", default="fig_examples")
    a = ap.parse_args()
    if a.random:
        pool = [p["key"] for p in photos if p["key"] not in a.exclude]
        keys = list(np.random.default_rng(a.seed).choice(pool, a.random, replace=False))
    else:
        keys = a.keys or default_keys(photos)
    by = {p["key"]: p for p in photos}
    S.apply_style(paper=True)
    cols = 3
    rows = int(np.ceil(len(keys) / cols))
    fig = plt.figure(figsize=(14.5, 4.3 * rows))
    gs = fig.add_gridspec(2 * rows, cols, height_ratios=[1, 0.36] * rows, hspace=0.05, wspace=0.06)
    for n, key in enumerate(keys):
        p = by[key]
        img = np.array(Image.open(C.ROOT / p["path"]).convert("RGB").resize(tuple(p["size"]), Image.BICUBIC))
        masks = np.load(OUT / "masks" / f"{key}.npz")
        ax = fig.add_subplot(gs[2 * (n // cols), n % cols])
        ax.imshow(img)
        lines = []
        for c in p["cues"]:
            m = masks[f"c{c['index']}"]
            col = KEPT if c["selected"] else DROP
            over = np.zeros(m.shape + (4,))
            over[m] = matplotlib.colors.to_rgba(col, 0.32 if c["selected"] else 0.16)
            ax.imshow(over)
            ax.contour(m.astype(float), levels=[0.5], colors=[col], linewidths=1.8,
                       linestyles="solid" if c["selected"] else "dashed")
            ys, xs = np.nonzero(m)
            ax.text(np.median(xs), np.median(ys), str(c["index"] + 1), color="white", fontsize=11, fontweight="bold",
                    ha="center", va="center", bbox=dict(boxstyle="circle,pad=0.25", fc=col, ec="white", lw=1))
            name = c["name"] if len(c["name"]) <= 40 else c["name"][:38] + "…"
            lines.append((col, f"{c['index'] + 1}  {'kept' if c['selected'] else 'dropped'}: {name}",
                          f"    {c['category']} · {c['scales_passed']}/8 scales · {100 * c['area']:.0f}% of frame · "
                          f"{density(c, p):.1f}× avg. density"))
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_anchor("S")
        tx = fig.add_subplot(gs[2 * (n // cols) + 1, n % cols])
        tx.axis("off")
        for i, (col, head, sub) in enumerate(lines):
            tx.text(0.0, 0.98 - 0.33 * i, head, color=col, fontsize=8.4, fontweight="bold", va="top", transform=tx.transAxes)
            tx.text(0.0, 0.98 - 0.33 * i - 0.14, sub, color="#424242", fontsize=7.6, va="top", transform=tx.transAxes)
    fig.suptitle("Cue table v1: LLM cues kept (blue, solid) or dropped (orange, dashed) by the attacker's filter",
                 x=0.01, ha="left", fontsize=11, y=0.94)
    S.save(fig, str(OUT / f"{a.name}.png"), dpi=170)
    fig.savefig(OUT / f"{a.name}.pdf", bbox_inches="tight")
    print("photos:", keys)


if __name__ == "__main__":
    main()
