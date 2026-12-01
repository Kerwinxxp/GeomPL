"""Is the protected region the sensitive part? Region vs exterior, per image (experiment C).

For each image (attacker's face-value beliefs): original O, location-free erase E of the protected region,
all-gray image B (no information).
  region   = O vs E  : what the protected region adds on top of everything else
  exterior = E vs B  : what the rest of the picture adds on top of nothing
measured two ways: unsigned mean-pair mPL (|Δ log-odds| / d, nats/1000 km) and signed true-city evidence
(Δ log p(true city), nats). Panels: scatter region vs exterior (one dot per image; above the diagonal = region
more sensitive), for both measures; and a per-image dumbbell of the signed evidence.
Output: results/fig_region_vs_exterior_<attacker>.png, results/region_vs_exterior.md
Run: python experiments/mpl_eps_expmech/viz_region_vs_exterior.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runtime import ROOT, RUNS  # noqa: E402

sys.path.insert(0, str(ROOT))
import data  # noqa: E402
import expmech as em  # noqa: E402
import scores  # noqa: E402

RESULTS = HERE / "results"
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1f1f1e", "#6b6a64", "#e4e3dd"


def blanks(attacker):
    out = {}
    for l in (RUNS / "extract_v2" / f"scores_{attacker}.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(l)
        stem, st = r["key"].split("|")
        if st == "blank":
            out[stem] = data.merge_logprobs(data.rewards_to_logprobs(r["rewards"]))
    return out


def rows_for(attacker):
    g = data.geometry()
    D = g["D_km"]
    n = len(D)
    ia, ib = em.pair_index(n)
    d = em.pair_dist_kkm(D)
    mpl = lambda lp: float((np.abs(lp[ia] - lp[ib]) / d).mean())  # noqa: E731
    B = blanks(attacker)
    jobs, t = scores.load("c1", "selected", attacker)
    rows = []
    for it in jobs["images"]:
        r = t.get(it["image_id"])
        stem = Path(it["image_id"]).stem
        if not r or not scores.complete(it, r) or stem not in B:
            continue
        L = it["gt_cluster"]
        lo, lE, lB = r["original"][0], scores.seed_mean(r["erase"]), B[stem]
        rows.append(dict(label=it["gt_label"], region_mpl=mpl(lo - lE), exterior_mpl=mpl(lE - lB),
                         region_te=float(lo[L] - lE[L]), exterior_te=float(lE[L] - lB[L]),
                         region_frac=it.get("mask_frac", float("nan"))))
    return rows


def plot(rows, attacker, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 1.35]))
    for ax, key, unit, title in ((axes[0], "mpl", "nats / 1000 km", "unsigned: mean-pair mPL"),
                                 (axes[1], "te", "nats", "signed: evidence for the true city")):
        x = np.array([r[f"exterior_{key}"] for r in rows])
        y = np.array([r[f"region_{key}"] for r in rows])
        lim = max(x.max(), y.max()) * 1.08
        lo_ = min(0, x.min(), y.min()) * 1.08
        ax.plot([lo_, lim], [lo_, lim], color=GRID, lw=1.2, zorder=1)
        ax.scatter(x, y, s=34, color=BLUE, alpha=0.8, edgecolor="white", lw=0.6, zorder=3)
        ax.scatter([np.median(x)], [np.median(y)], marker="D", s=70, color=ORANGE, edgecolor="white", lw=0.8,
                   zorder=4, label=f"median: region {np.median(y):.2f}, exterior {np.median(x):.2f}")
        above = int((y > x).sum())
        ax.text(0.03, 0.96, f"region > exterior in {above}/{len(rows)} images", transform=ax.transAxes,
                fontsize=9, va="top", color=INK)
        ax.set_xlim(lo_, lim)
        ax.set_ylim(lo_, lim)
        ax.set_xlabel(f"exterior: erase vs all-gray ({unit})", fontsize=9)
        ax.set_ylabel(f"protected region: original vs erase ({unit})", fontsize=9)
        ax.set_title(title, fontsize=10, loc="left")
        ax.grid(True, color=GRID, lw=0.8)
        ax.legend(fontsize=8, frameon=False, loc="lower right")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=8)
    ax = axes[2]
    order = np.argsort([r["region_te"] for r in rows])[::-1]
    ys = np.arange(len(order))
    for k, i in enumerate(order):
        r = rows[i]
        ax.plot([r["exterior_te"], r["region_te"]], [k, k], color=GRID, lw=1.6, zorder=1)
    ax.scatter([rows[i]["exterior_te"] for i in order], ys, s=22, color=MUTED, zorder=3, label="exterior")
    ax.scatter([rows[i]["region_te"] for i in order], ys, s=22, color=BLUE, zorder=4, label="protected region")
    ax.set_yticks(ys)
    ax.set_yticklabels([rows[i]["label"][:22] for i in order], fontsize=6.5)
    ax.invert_yaxis()
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_xlabel("evidence for the true city (nats)", fontsize=9)
    ax.set_title("per image, signed evidence", fontsize=10, loc="left")
    ax.grid(True, axis="x", color=GRID, lw=0.8)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="x", labelsize=8)
    fig.suptitle(f"Protected region vs the rest of the image, experiment C ({len(rows)} images), attacker {attacker}",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    lines = ["# Protected region vs exterior (experiment C)", "",
             "region = original vs erase; exterior = erase vs all-gray. Medians; 'n>' = images with region > exterior.", "",
             "| attacker | n | region mPL | exterior mPL | n> | region evidence (nats) | exterior evidence | n> | region share |",
             "|---|---|---|---|---|---|---|---|---|"]
    for att in ("georanker", "streetclip"):
        rows = rows_for(att)
        if not rows:
            continue
        plot(rows, att, RESULTS / f"fig_region_vs_exterior_{att}.png")
        rm, xm = np.median([r["region_mpl"] for r in rows]), np.median([r["exterior_mpl"] for r in rows])
        rt, xt = np.median([r["region_te"] for r in rows]), np.median([r["exterior_te"] for r in rows])
        share = np.median([r["region_te"] / (r["region_te"] + r["exterior_te"]) for r in rows
                           if r["region_te"] + r["exterior_te"] > 0])
        lines.append(f"| {att} | {len(rows)} | {rm:.3f} | {xm:.3f} | {sum(r['region_mpl'] > r['exterior_mpl'] for r in rows)} | "
                     f"{rt:+.2f} | {xt:+.2f} | {sum(r['region_te'] > r['exterior_te'] for r in rows)} | {share:.0%} |")
    (RESULTS / "region_vs_exterior.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
