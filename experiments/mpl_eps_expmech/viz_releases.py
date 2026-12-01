"""Released images at five epsilons (equally spaced 1..50), one row per image.

For each image: the original, then one release per epsilon; the protected region is outlined in red in
every panel. A release is one
draw L' ~ W_eps(.|L) from the exponential mechanism (fixed random seed per image), shown as the experiment-C render
of the protected cue set at L' (renderer seed 0). Under each release: epsilon, the drawn city, its distance from the
true city, and P(L' = L) at that epsilon.
Output: results/fig_releases_eps.png
Run: python experiments/mpl_eps_expmech/viz_releases.py [stem ...]
"""
import hashlib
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
from scores import release_path  # noqa: E402

RESULTS = HERE / "results"
RUN = RUNS / "c1" / "selected"
EPS = np.linspace(1, 50, 5)
DEFAULT = ["754881567_128bec18c6_1427_78247883@N00", "468114689_6f7d634bae_220_7885919@N07",
           "479751616_1402e5dee7_224_15632944@N00"]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from viz_c import outline, region_of

    stems = sys.argv[1:] or DEFAULT
    g = data.geometry()
    D, C = g["D_km"], g["clusters"]
    jobs, _ = scores.load("c1", "selected")
    recs = {r["image_id"]: r for r in data.load_images()}
    items = [next(i for i in jobs["images"] if Path(i["image_id"]).stem == s) for s in stems]
    aspects = []
    rows = []
    for it in items:
        rec = recs[it["image_id"]]
        L = it["gt_cluster"]
        region, names = region_of(rec, it)
        orig = np.asarray(data.load_image(rec))
        rng = np.random.default_rng(int(hashlib.sha256(it["image_id"].encode()).hexdigest()[:8], 16))
        panels = [(outline(orig, region, width=5), "original", f"protected: {', '.join(n[:20] for n in names)}")]
        for eps in EPS:
            w = em.mechanism(D, eps)[L]
            c = int(rng.choice(len(w), p=w))
            img = outline(np.asarray(Image.open(release_path(RUN, it["image_id"], c, 0))), region, width=5)
            panels.append((img, f"eps = {eps:g}", f"L' = {C[c][:26]}\n{D[L, c]:.0f} km from L;  P(L'=L) = {w[L]:.2f}"))
        rows.append((it["gt_label"], panels))
        aspects.append(orig.shape[0] / orig.shape[1])
    ncol = 1 + len(EPS)
    w_in = 3.3
    heights = [w_in * a + 0.9 for a in aspects]
    fig, axes = plt.subplots(len(rows), ncol, figsize=(w_in * ncol, sum(heights) + 0.5), squeeze=False,
                             gridspec_kw=dict(height_ratios=heights))
    for r, (label, panels) in enumerate(rows):
        for c, (img, head, sub) in enumerate(panels):
            ax = axes[r][c]
            ax.imshow(img)
            ax.set_title(f"{label}: {head}" if c == 0 else head, fontsize=10.5, loc="left",
                         fontweight="bold" if c else "normal")
            ax.text(0, -0.03, sub, transform=ax.transAxes, fontsize=8.5, va="top", color="#3d3d3a")
            ax.axis("off")
    fig.suptitle("Released images at five epsilons (one draw of the fake city per epsilon; the outlined region is "
                 "re-rendered as it would look at L')", x=0.01, ha="left", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(RESULTS / "fig_releases_eps.png", dpi=140)
    plt.close(fig)
    print(RESULTS / "fig_releases_eps.png")
    for label, panels in rows:
        print(label, [(h, s.replace("\n", " | ")) for _, h, s in panels[1:]])


if __name__ == "__main__":
    main()
