"""Unit tests for expmech (pure numpy). Run: python -m pytest experiments/mpl_eps_expmech -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import expmech as em  # noqa: E402


def toy_world(n=6, seed=0):
    rng = np.random.default_rng(seed)
    latlon = np.column_stack([rng.uniform(-60, 60, n), rng.uniform(-180, 180, n)])
    from data import haversine_matrix
    return haversine_matrix(latlon)


def test_mechanism_rows_normalised_and_limits():
    D = toy_world()
    for eps in (0.0, 0.5, 5.0):
        W = em.mechanism(D, eps)
        assert np.allclose(W.sum(1), 1.0)
    assert np.allclose(em.mechanism(D, 0.0), 1 / D.shape[0])
    assert np.allclose(np.diag(em.mechanism(D, 1e4)), 1.0)


def test_mechanism_is_eps_d_mdp():
    D = toy_world(8)
    for eps in (0.3, 2.0, 10.0):
        logW = np.log(em.mechanism(D, eps))
        # for every output c', |log W[a,c'] - log W[b,c']| <= eps * d(a,b)
        gap = np.abs(logW[:, None, :] - logW[None, :, :])
        bound = eps * D[:, :, None] / 1000.0
        assert np.all(gap <= bound + 1e-9)


def test_ideal_curve_bounded_by_eps():
    D = toy_world(8)
    for eps in (0.1, 1.0, 20.0):
        for L in range(D.shape[0]):
            pairs = em.ideal_pairs(D, eps, L)
            assert np.all(pairs <= eps + 1e-9)


def test_pair_index_and_distances():
    D = toy_world(5)
    ia, ib = em.pair_index(5)
    assert len(ia) == 10 and np.all(ia < ib)
    assert np.allclose(em.pair_dist_kkm(D)[0], D[ia[0], ib[0]] / 1000)


def test_empirical_curves_zero_at_eps0_and_identical_renders():
    D = toy_world(6)
    n = D.shape[0]
    rng = np.random.default_rng(1)
    logq = np.log(rng.dirichlet(np.ones(n), size=n))       # one render per c'
    design = em.Design.exact(n)
    out = em.empirical_pairs(logq, D, design, eps=0.0, true_idx=2)
    assert np.allclose(out["sys"], 0.0)
    same = np.repeat(logq[:1], n, axis=0)                    # renders ignore c'
    out = em.empirical_pairs(same, D, design, eps=3.0, true_idx=2)
    assert np.allclose(out["sys"], 0.0) and np.allclose(out["draw"], 0.0)


def test_draw_dominates_sys():
    D = toy_world(6)
    n = D.shape[0]
    logq = np.log(np.random.default_rng(3).dirichlet(np.ones(n), size=n))
    design = em.Design.exact(n)
    for eps in (0.5, 5.0):
        out = em.empirical_pairs(logq, D, design, eps=eps, true_idx=0)
        assert np.all(out["draw"] >= out["sys"] - 1e-12)      # triangle inequality


def test_sampled_design_is_exact_when_everything_is_sampled():
    D = toy_world(7)
    n = D.shape[0]
    logq = np.log(np.random.default_rng(4).dirichlet(np.ones(n), size=n))
    exact = em.empirical_pairs(logq, D, em.Design.exact(n), eps=1.5, true_idx=3)
    near = np.argsort(D[3])[:3]
    far = np.setdiff1d(np.arange(n), near)
    design = em.Design(rendered=np.concatenate([near, far]), n_near=3, n_far_total=len(far))
    approx = em.empirical_pairs(logq[design.rendered], D, design, eps=1.5, true_idx=3)
    assert np.allclose(exact["sys"], approx["sys"]) and np.allclose(exact["draw"], approx["draw"])


def test_aggregate_bins():
    d = np.array([0.05, 0.3, 1.0, 3.0])
    v = np.array([1.0, 2.0, 3.0, 4.0])
    agg = em.aggregate(v, d, bins_km=(0, 100, 500, 2000, np.inf))
    assert agg["mean"] == pytest.approx(2.5) and agg["max"] == 4.0
    assert agg["bins"] == [1.0, 2.0, 3.0, 4.0]


def test_decoy_gain_positive_when_renders_point_at_target():
    n = 5
    logq = np.full((n, n), np.log(0.1 / (n - 1)))
    np.fill_diagonal(logq, np.log(0.9))
    g = em.decoy_gain(logq, rendered=np.arange(n))
    assert np.all(g > 0)


def test_aware_attacker_bound_and_limits():
    """Mechanism-aware mPL: exactly <= eps for every pair, 0 at eps=0, face value at large eps."""
    from analyze_c_aware import aware_pairs
    D = toy_world(9)
    n = D.shape[0]
    ia, ib = em.pair_index(n)
    d = em.pair_dist_kkm(D)
    rng = np.random.default_rng(7)
    logq = np.log(rng.dirichlet(np.ones(n)))
    for eps in (0.2, 1.0, 10.0):
        assert np.all(aware_pairs(logq, em.mechanism(D, eps), ia, ib, d) <= eps + 1e-9)
    assert np.allclose(aware_pairs(logq, em.mechanism(D, 0.0), ia, ib, d), 0.0)
    face = np.abs(em.logodds_pairs(logq[None])[0]) / d
    assert np.allclose(aware_pairs(logq, em.mechanism(D, 1e5), ia, ib, d), face, atol=1e-6)
    # region channel: likelihood ratio against the erase; same bound, same limits
    lqE = np.log(rng.dirichlet(np.ones(n)))
    for eps in (0.2, 1.0, 10.0):
        assert np.all(aware_pairs(logq, em.mechanism(D, eps), ia, ib, d, lqE) <= eps + 1e-9)
    assert np.allclose(aware_pairs(logq, em.mechanism(D, 0.0), ia, ib, d, lqE), 0.0)
    face_region = np.abs(em.logodds_pairs((logq - lqE)[None])[0]) / d
    assert np.allclose(aware_pairs(logq, em.mechanism(D, 1e5), ia, ib, d, lqE), face_region, atol=1e-6)
