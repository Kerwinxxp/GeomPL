"""Exponential mechanism on the city set and the three mPL-vs-epsilon curves (pure numpy).

Units: distances in km in D; epsilon and mPL in nats per 1000 km.

Mechanism  W_eps[L, c'] = exp(-eps d(L,c')/2) / sum_c'' exp(-eps d(L,c'')/2)   (eps*d-mDP on C)

For one image with true city L, the attacker's log-belief after rendering the protected
region "as at c'" is logq[c'] (a row over C). With l_c'(a,b) = logq[c',a] - logq[c',b]:

  reference   l_0      = sum_c' W_0[c'] l_c'            (eps = 0: c' uniform on C)
  systematic  mPL_sys  = |sum_c' W_eps[L,c'] l_c' - l_0| / d(a,b)
  per-draw    mPL_draw = sum_c' W_eps[L,c'] |l_c' - l_0| / d(a,b)
  ideal       mPL_ideal= sum_c' W_eps[L,c'] |log W_eps[a,c'] - log W_eps[b,c']| / d(a,b)  (<= eps)

When only a subset of c' is rendered (Design with near + sampled far), the sums use
self-normalised Horvitz-Thompson weights: near c' exact, each sampled far c' stands for
n_far_total / n_sampled of the far pool.
"""
from dataclasses import dataclass

import numpy as np


def mechanism(D_km, eps):
    """Row-stochastic W[L, c'] of the exponential mechanism."""
    logits = -eps * np.asarray(D_km, float) / 1000.0 / 2.0
    logits -= logits.max(1, keepdims=True)
    W = np.exp(logits)
    return W / W.sum(1, keepdims=True)


def pair_index(n):
    return np.triu_indices(n, k=1)


def pair_dist_kkm(D_km):
    ia, ib = pair_index(D_km.shape[0])
    return D_km[ia, ib] / 1000.0


def ideal_pairs(D_km, eps, true_idx):
    """Per-pair mPL of an attacker that knows the mechanism and observes L' itself."""
    W = mechanism(D_km, eps)
    logW = np.log(W)
    ia, ib = pair_index(D_km.shape[0])
    gap = np.abs(logW[ia] - logW[ib])              # (pairs, c')
    return gap @ W[true_idx] / pair_dist_kkm(D_km)


@dataclass
class Design:
    """Which c' were rendered: rendered[:n_near] are exact, the rest a uniform sample of
    a far pool of size n_far_total."""
    rendered: np.ndarray
    n_near: int
    n_far_total: int = 0

    @classmethod
    def exact(cls, n):
        return cls(rendered=np.arange(n), n_near=n, n_far_total=0)

    @classmethod
    def near_plus_sample(cls, D_km, true_idx, k_near, m_far, rng):
        order = np.argsort(D_km[true_idx], kind="stable")
        near, pool = order[:k_near], order[k_near:]
        m = min(m_far, len(pool))
        far = np.sort(rng.choice(pool, size=m, replace=False)) if m else np.array([], int)
        return cls(rendered=np.concatenate([near, far]).astype(int), n_near=len(near), n_far_total=len(pool))

    def weights(self, D_km, eps, true_idx):
        """Self-normalised estimator weights over the rendered c', and the far mass."""
        w_full = mechanism(D_km, eps)[true_idx]
        w = w_full[self.rendered].copy()
        n_far = len(self.rendered) - self.n_near
        if n_far:
            w[self.n_near:] *= self.n_far_total / n_far
        far_mass = float(w_full.sum() - w_full[self.rendered[: self.n_near]].sum())
        return w / w.sum(), far_mass


def logodds_pairs(logq):
    """(R, n) log-beliefs -> (R, pairs) log-odds l(a,b) = logq[a] - logq[b]."""
    ia, ib = pair_index(logq.shape[1])
    return logq[:, ia] - logq[:, ib]


def empirical_pairs(logq, D_km, design, eps, true_idx, reference_logq=None):
    """Per-pair systematic and per-draw mPL for one image at one epsilon.

    logq: (len(design.rendered), n) merged log-beliefs, rows in design.rendered order.
    reference_logq: optional extra rows (e.g. the original image) measured against l_0.
    """
    d = pair_dist_kkm(D_km)
    l = logodds_pairs(np.asarray(logq, float))
    w0, _ = design.weights(D_km, 0.0, true_idx)
    we, far_mass = design.weights(D_km, eps, true_idx)
    l0 = w0 @ l
    out = dict(sys=np.abs(we @ l - l0) / d,
               draw=(we @ np.abs(l - l0)) / d,
               far_mass=far_mass)
    if reference_logq is not None:
        lr = logodds_pairs(np.atleast_2d(np.asarray(reference_logq, float)))
        out["reference"] = np.abs(lr - l0) / d
    return out


def true_evidence(logq, D_km, design, eps, true_idx):
    """Signed change of log-belief in the true city relative to the eps=0 reference."""
    lt = np.asarray(logq, float)[:, true_idx]
    w0, _ = design.weights(D_km, 0.0, true_idx)
    we, _ = design.weights(D_km, eps, true_idx)
    return float(we @ lt - w0 @ lt)


def decoy_gain(logq, rendered):
    """g(c') = log q_{c'}(c') - mean_{c'' != c'} log q_{c''}(c'), for each rendered c'."""
    logq = np.asarray(logq, float)
    cols = logq[:, rendered]                       # (R, R): row = render, col = target c'
    R = len(rendered)
    own = np.diag(cols)
    others = (cols.sum(0) - own) / (R - 1)
    return own - others


def aggregate(values, d_kkm, bins_km=(0, 100, 500, 2000, np.inf)):
    """Mean pair, max pair and mean per distance bin (bins in km)."""
    v = np.asarray(values, float)
    km = np.asarray(d_kkm, float) * 1000.0
    bins = []
    for lo, hi in zip(bins_km[:-1], bins_km[1:]):
        sel = (km >= lo) & (km < hi)
        bins.append(float(v[sel].mean()) if sel.any() else float("nan"))
    return dict(mean=float(v.mean()), max=float(v.max()), bins=bins)


def expected_displacement_km(D_km, eps, true_idx):
    return float(mechanism(D_km, eps)[true_idx] @ D_km[true_idx])
