"""Gap filling, second level: split the rest blocks that pass the filter into two sub-blocks and
choose the contexts in which the two are compared.  Fixed before any second-level result is seen.

Which blocks.  A rest block is refined if, on the first-level estimate (K = 4, gapfill_shapley.json),
its evidence density exceeds the photo's average at 5 or more of the 8 scales.

How.  The block is split in two by the same SLIC-and-merge procedure as gapfill_blocks.py (finer
superpixels, 48 seeds; a median cut along the longer side if the block is a single superpixel).

Contexts.  With sub-blocks a and b of block j, the Owen value gives
    phi_a = (phi_j + Delta) / 2,  phi_b = (phi_j - Delta) / 2,
    Delta = sum over S of w(S) [v(S + a) - v(S + b)],
S ranging over the subsets of the other six first-level players with Shapley weights (each size
0..6 has total weight 1/7).  phi_j is the exact first-level value; Delta needs new renders only.
Delta is estimated on a stratified sample of 20 contexts: the empty and the full set, and, for the
size pairs (1, 5), (2, 4), (3, 3), three random sets together with their complements.

Writes RUNS/gapfill2/<key>.npz (sub: -1 outside refined blocks, else 2 * block + {0, 1};
blocks: refined block ids; contexts: (n_blocks, 20, 7) bool, kept players, the block's own column
False) and RUNS/gapfill2_check.png.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gapfill_blocks as G  # noqa: E402  (activates the environment)
import common as C  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

MIN_SCALES = 5
N = 7


def refined_blocks(rec):
    P, area, total = np.array(rec["phi"]), np.array(rec["area"])[:, None], np.array(rec["total"])[None]
    ok = ((P / area > total) & (total > 0)).sum(1) >= MIN_SCALES
    return [j for j in range(3, N) if ok[j]]


def split_two(img, region):
    lab = G.split_rest(img, region, n=2, k=48)
    if lab.max() < 1:                                  # one superpixel: median cut along the longer side
        ys, xs = np.nonzero(region)
        along = ys if np.ptp(ys) >= np.ptp(xs) else xs
        lab = np.full(region.shape, -1, np.int8)
        lab[ys, xs] = (along > np.median(along)).astype(np.int8)
    return lab


def contexts(j, rng):
    others = [i for i in range(N) if i != j]
    sets = [(), tuple(others)]
    for size in (1, 2, 3):
        pool = list(combinations(others, size))
        if size == 3:                                  # keep one of each complementary pair
            pool = [s for s in pool if others[0] in s]
        for i in rng.choice(len(pool), 3, replace=False):
            s = pool[i]
            sets += [s, tuple(o for o in others if o not in s)]
    Z = np.zeros((len(sets), N), bool)
    for r, s in enumerate(sets):
        Z[r, list(s)] = True
    return Z


def main():
    plan = json.loads((C.RUNS / "plan.json").read_text(encoding="utf-8"))
    first = json.loads((C.RUNS / "gapfill_shapley.json").read_text(encoding="utf-8"))
    (C.RUNS / "gapfill2").mkdir(exist_ok=True)
    tiles, total = [], 0
    for p in plan:
        key = p["key"]
        img = cv2.imread(str(C.RUNS / "render" / key / "original.png"))
        blocks = np.load(C.RUNS / "gapfill" / f"{key}.npz")["blocks"]
        todo = refined_blocks(first[key])
        rng = np.random.default_rng(int(key))
        sub = np.full(blocks.shape, -1, np.int8)
        Z = []
        for j in todo:
            region = blocks == j - 3
            two = split_two(img, region)
            assert ((two >= 0) == region).all() and two.max() == 1
            sub[region] = 2 * (j - 3) + two[region]
            Z.append(contexts(j, rng))
        np.savez_compressed(C.RUNS / "gapfill2" / f"{key}.npz", sub=sub, blocks=np.array(todo, int),
                            contexts=np.array(Z, bool).reshape(len(todo), 20, N))
        total += len(todo)
        print(key, "refined blocks", [j - 3 for j in todo], "sub areas",
              [np.round([(sub == 2 * (j - 3) + h).mean() for h in (0, 1)], 3).tolist() for j in todo], flush=True)
        vis = (0.35 * img + 0.65 * 255).astype(np.float64)
        colours = np.array([[60, 60, 230], [60, 200, 60], [230, 140, 40], [200, 60, 200]], np.float64)
        for j in todo:
            for h, mix in ((0, 0.75), (1, 0.35)):
                m = sub == 2 * (j - 3) + h
                vis[m] = (1 - mix) * img[m] + mix * colours[j - 3]
        tiles.append(cv2.resize(vis.astype(np.uint8), (240, 160)))
    print(total, "blocks refined")
    rows = [np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]
    cv2.imwrite(str(C.RUNS / "gapfill2_check.png"), np.vstack(rows))


if __name__ == "__main__":
    main()
