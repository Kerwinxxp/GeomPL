"""Gap filling, step 1: split the rest of every photo (everything outside the three LLM/SAM3 cue
regions) into N_BLOCKS content-following blocks, so that the attacker can be asked where the
evidence the LLM did not propose sits.  Defined before any gap-filling result is looked at.

Blocks: the SLIC superpixels of partition.py, restricted to the rest and split into connected
pieces; then the smallest piece is merged into the rest-neighbour it shares the longest border with
(the nearest piece by centroid if it touches none) until N_BLOCKS remain.  Colour and position only.

Players of the gap-filling game: cue 0, cue 1, cue 2 (masks r0, r1, r2) and blocks 0..N_BLOCKS-1.
Writes RUNS/gapfill/<key>.npz (blocks: -1 inside the cue union, else block id) and
RUNS/gapfill_check.png.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import partition as P  # noqa: E402  (activates the environment)
import common as C  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

N_BLOCKS = 4


def split_rest(img, rest, n=N_BLOCKS, k=2 * P.N_SEG):
    """Split the bool region `rest` into n content-following parts (-1 outside)."""
    sp = P.slic(img, k=k)
    lab = np.full(sp.shape, -1, np.int32)
    nxt = 0
    for c in np.unique(sp[rest]):
        npieces, cc = cv2.connectedComponents(((sp == c) & rest).astype(np.uint8), connectivity=4)
        for i in range(1, npieces):
            lab[cc == i] = nxt
            nxt += 1
    yy, xx = np.mgrid[0:lab.shape[0], 0:lab.shape[1]]
    while True:
        ids, area = np.unique(lab[rest], return_counts=True)
        if len(ids) <= n:
            break
        small = ids[np.argmin(area)]
        m = lab == small
        ring = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~m & rest
        if ring.any():
            nb, cnt = np.unique(lab[ring], return_counts=True)
            target = nb[np.argmax(cnt)]
        else:
            cy, cx = yy[m].mean(), xx[m].mean()
            others = [i for i in ids if i != small]
            target = min(others, key=lambda i: (yy[lab == i].mean() - cy) ** 2 + (xx[lab == i].mean() - cx) ** 2)
        lab[m] = target
    out = np.full(lab.shape, -1, np.int8)
    for j, i in enumerate(np.unique(lab[rest])):
        out[lab == i] = j
    return out


def main():
    plan = json.loads((C.RUNS / "plan.json").read_text(encoding="utf-8"))
    (C.RUNS / "gapfill").mkdir(exist_ok=True)
    tiles = []
    for p in plan:
        img = cv2.imread(str(C.RUNS / "render" / p["key"] / "original.png"))
        masks = np.load(C.RUNS / "masks" / f"{p['key']}.npz")
        union = np.logical_or.reduce([masks[f"r{k}"] for k in range(3)])
        blocks = split_rest(img, ~union)
        assert ((blocks >= 0) == ~union).all() and blocks.max() == N_BLOCKS - 1
        np.savez_compressed(C.RUNS / "gapfill" / f"{p['key']}.npz", blocks=blocks)
        print(p["key"], "cue union", round(float(union.mean()), 2), "blocks",
              np.round(np.bincount(blocks[blocks >= 0]) / blocks.size, 2).tolist(), flush=True)
        colours = np.array([[60, 60, 230], [60, 200, 60], [230, 140, 40], [200, 60, 200]], np.float64)
        vis = img.astype(np.float64)
        for j in range(N_BLOCKS):
            vis[blocks == j] = 0.55 * vis[blocks == j] + 0.45 * colours[j]
        vis[union] = 0.35 * vis[union] + 0.65 * 255
        tiles.append(cv2.resize(vis.astype(np.uint8), (240, 160)))
    rows = [np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]
    cv2.imwrite(str(C.RUNS / "gapfill_check.png"), np.vstack(rows))


if __name__ == "__main__":
    main()
