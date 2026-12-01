"""Item 5: partition every photo into N_SEG content-following segments and draw the KernelSHAP
coalitions.  Defined before any partition result is looked at.

Partition: SLIC superpixels (k-means on Lab colour + position, 2*N_SEG seeds, own numpy code); then the smallest segment is
merged into the neighbour it shares the longest border with until N_SEG remain.  The partition
uses colour and position only (no cue masks), so it is independent of the LLM/SAM3 cue choice.

Coalitions: KernelSHAP paired sampling.  N_PAIRS pairs (S, complement of S); the size |S| is drawn
with probability proportional to (n-1) / (|S| (n-|S|)), then S uniformly among subsets of that size.
The full coalition is the original photo and the empty one the fully inpainted photo (state x012),
both rendered already.  Writes RUNS/partition/<key>.npz (labels, coalitions).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

C.activate("streetclip")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

N_SEG = 12
N_PAIRS = 24


def slic(img, k=2 * N_SEG, compactness=20.0, iters=10, work=160):
    """SLIC superpixels (k-means on Lab colour + position from a grid start), computed at `work` px
    on the long side, split into connected pieces, upsampled to the full frame."""
    H, W = img.shape[:2]
    s = work / max(H, W)
    h, w = max(8, int(H * s)), max(8, int(W * s))
    lab = cv2.cvtColor(cv2.GaussianBlur(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA), (3, 3), 0),
                       cv2.COLOR_BGR2LAB).astype(np.float64)
    step = np.sqrt(h * w / k)
    yy, xx = np.mgrid[0:h, 0:w]
    feat = np.concatenate([lab.reshape(-1, 3), (compactness / step) * np.stack([yy.ravel(), xx.ravel()], 1)], 1)
    gy = np.arange(step / 2, h, step)
    gx = np.arange(step / 2, w, step)
    centres = np.array([feat[int(y) * w + int(x)] for y in gy for x in gx])
    for _ in range(iters):
        d = ((feat[:, None, :] - centres[None]) ** 2).sum(-1)
        assign = d.argmin(1)
        centres = np.array([feat[assign == c].mean(0) if (assign == c).any() else centres[c]
                            for c in range(len(centres))])
    small = assign.reshape(h, w).astype(np.int32)
    pieces = np.zeros_like(small)
    nxt = 0
    for c in np.unique(small):                       # each connected piece becomes its own label
        n, cc = cv2.connectedComponents((small == c).astype(np.uint8), connectivity=4)
        for i in range(1, n):
            pieces[cc == i] = nxt
            nxt += 1
    return cv2.resize(pieces, (W, H), interpolation=cv2.INTER_NEAREST)


def merge_to(labels, n):
    labels = labels.copy()
    while True:
        ids, area = np.unique(labels, return_counts=True)
        if len(ids) <= n:
            break
        small = ids[np.argmin(area)]
        m = labels == small
        ring = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~m
        nb, cnt = np.unique(labels[ring], return_counts=True)
        labels[m] = nb[np.argmax(cnt)]
    _, inv = np.unique(labels, return_inverse=True)
    return inv.reshape(labels.shape)


def coalitions(n, pairs, rng):
    sizes = np.arange(1, n)
    p = (n - 1) / (sizes * (n - sizes))
    p = p / p.sum()
    out = []
    for _ in range(pairs):
        s = rng.choice(sizes, p=p)
        z = np.zeros(n, bool)
        z[rng.choice(n, s, replace=False)] = True
        out += [z, ~z]
    return np.array(out)


def main():
    plan = json.loads((C.RUNS / "plan.json").read_text(encoding="utf-8"))
    (C.RUNS / "partition").mkdir(exist_ok=True)
    for p in plan:
        img = cv2.imread(str(C.RUNS / "render" / p["key"] / "original.png"))
        H, W = img.shape[:2]
        labels = merge_to(slic(img), N_SEG)
        n = int(labels.max()) + 1
        rng = np.random.default_rng(int(p["key"]))
        Z = coalitions(n, N_PAIRS, rng)
        np.savez_compressed(C.RUNS / "partition" / f"{p['key']}.npz", labels=labels.astype(np.uint8), Z=Z)
        print(p["key"], n, "segments; area fractions",
              np.round(np.bincount(labels.ravel()) / labels.size, 2).tolist(), flush=True)


if __name__ == "__main__":
    main()
