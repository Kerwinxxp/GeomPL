"""Build one conditioning vector per (target location Z, arm) from Z and the public corpus only.

Targets: the three dev targets (New York, Rome, Bangkok) plus nine more chosen from the
150-location support by farthest-point sampling (deterministic, outcome-blind).
Writes RUNS/cond.npz and RUNS/cond.json; prints the held-out quality of the GPS map.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

K = 16
DEV_TARGETS = ["loc_0080", "loc_0092", "loc_0015"]


def ridge(x, y, lam):
    xm, ym = x.mean(0), y.mean(0)
    xc = x - xm
    w = np.linalg.solve(xc.T @ xc + lam * np.eye(x.shape[1]), xc.T @ (y - ym))
    return lambda q: (q - xm) @ w + ym


def cos(a, b):
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return (a * b).sum(-1)


def pick_targets(gallery):
    ids = [g["location_id"] for g in gallery]
    gps = np.array([g["gps"] for g in gallery])
    chosen = [ids.index(t) for t in DEV_TARGETS]
    while len(chosen) < 12:
        d = np.min(np.stack([C.haversine_km(gps[c][None], gps) for c in chosen]), axis=0)
        d[chosen] = -1
        chosen.append(int(np.argmax(d)))
    return chosen


def main():
    z, zl = np.load(C.RUNS / "emb.npz"), np.load(C.RUNS / "emb_loc.npz")
    gallery = json.loads(C.GALLERY.read_text(encoding="utf-8"))
    g, h, gps, e_corpus = z["g"], z["h"], z["gps"], zl["e_corpus"]
    scale = float(zl["logit_scale"])
    norm = float(np.median(np.linalg.norm(h, axis=1)))

    # held-out check of the GPS -> image-embedding map (5 folds), against a mean-embedding baseline
    rng = np.random.default_rng(20261004)
    folds = rng.permutation(len(h)) % 5
    report = {}
    for lam in (0.1, 1.0, 10.0, 100.0):
        c_map, c_mean = [], []
        for f in range(5):
            tr, te = folds != f, folds == f
            fwd = ridge(e_corpus[tr], h[tr], lam)
            c_map.append(cos(fwd(e_corpus[te]), h[te]).mean())
            c_mean.append(cos(np.tile(h[tr].mean(0), (te.sum(), 1)), h[te]).mean())
        report[lam] = (float(np.mean(c_map)), float(np.mean(c_mean)))
    lam = max(report, key=lambda k: report[k][0])
    print("GPS->embedding map, held-out cosine (map, global-mean baseline):", report, "chosen", lam)
    fmap = ridge(e_corpus, h, lam)

    targets = pick_targets(gallery)
    e_loc = z["e"]
    vecs, rows = {}, []
    for t in targets:
        loc = gallery[t]
        dist = C.haversine_km(np.array(loc["gps"])[None], gps)
        knn = np.argsort(dist)[:K]
        sim = g @ e_loc[t]
        top = np.argsort(-sim)[:K]
        w = np.exp(scale * (sim[top] - sim[top].max()))
        w /= w.sum()
        cand = {"gps_knn": h[knn].mean(0), "geoclip_soft": (w[:, None] * h[top]).sum(0),
                "geoclip_map": fmap(e_loc[t][None])[0]}
        for arm, v in cand.items():
            vecs[f"{loc['location_id']}|{arm}"] = v / np.linalg.norm(v) * norm
        rows.append(dict(index=t, location_id=loc["location_id"], name=loc["display_name"], gps=loc["gps"],
                         knn_median_km=float(np.median(dist[knn])), knn_max_km=float(dist[knn].max()),
                         soft_top_median_km=float(np.median(dist[top])),
                         soft_weight_max=float(w.max())))
        print(f"{loc['location_id']} {loc['display_name']:<34} knn median {np.median(dist[knn]):8.0f} km"
              f" | soft-top median {np.median(dist[top]):8.0f} km, max weight {w.max():.2f}")
    np.savez_compressed(C.RUNS / "cond.npz", keys=np.array(list(vecs)), vecs=np.array(list(vecs.values())))
    (C.RUNS / "cond.json").write_text(json.dumps(dict(targets=rows, ridge_lambda=lam, map_heldout=report,
                                                      embed_norm=norm, k=K), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
