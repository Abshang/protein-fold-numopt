import numpy as np
import pytest

from pfold.data.corrupt import contact_mask, flip_contacts
from pfold.data.pdb import dist_map
from pfold.energy.bounds import backbone_bounds, binary_bounds, violations
from pfold.energy.stress import hess, resid, stress
from pfold.geometry.chirality import hand
from pfold.geometry.mds import classical_mds
from pfold.optim import LBFGS


def setup(n=12, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=3 * n) * 4.0
    lo = rng.uniform(2.0, 6.0, (n, n))
    lo = np.triu(lo, 1)
    lo = lo + lo.T
    hi = lo + np.triu(rng.uniform(0.0, 5.0, (n, n)), 1)
    hi = np.triu(hi, 1)
    hi = hi + hi.T
    hi[::3, :] = np.inf
    hi[:, ::3] = np.inf
    w = np.triu(rng.uniform(0.5, 2.0, (n, n)), 1)
    w = w + w.T
    return x, lo, hi, w


def test_bounds_grad_fd():
    x, lo, hi, w = setup()
    _, g = stress(x, lo, w, hi)
    e = 1e-6
    gf = np.zeros_like(x)
    for i in range(len(x)):
        d = np.zeros_like(x)
        d[i] = e
        gf[i] = (stress(x + d, lo, w, hi)[0] - stress(x - d, lo, w, hi)[0]) / (2 * e)
    assert np.allclose(g, gf, rtol=1e-4, atol=1e-5)


def test_bounds_resid_matches():
    x, lo, hi, w = setup()
    f, g = stress(x, lo, w, hi)
    r, J = resid(x, lo, w, hi)
    assert np.isclose(r @ r, f)
    assert np.allclose(2.0 * J.T @ r, g)


def test_bounds_hess_fd():
    x, lo, hi, w = setup()
    H = hess(x, lo, w, hi)
    e = 1e-6
    Hf = np.zeros_like(H)
    for i in range(len(x)):
        d = np.zeros_like(x)
        d[i] = e
        Hf[:, i] = (stress(x + d, lo, w, hi)[1] - stress(x - d, lo, w, hi)[1]) / (2 * e)
    assert np.allclose(H, Hf, rtol=1e-4, atol=1e-5)


def test_native_satisfies(helix):
    n = len(helix)
    D = dist_map(helix)
    C = contact_mask(D, 8.0, 1)
    lo, hi, W = binary_bounds(C, 8.0, bond=D[0, 1])
    assert violations(helix, lo, hi, W, 0.1) == 0
    f, _ = stress(helix.ravel(), lo, W, hi)
    assert f < 1e-3 and n == len(helix)


def test_hand(helix):
    assert hand(helix) > 0
    assert hand(helix * np.array([1.0, 1.0, -1.0])) < 0


def test_flip_contacts(helix):
    C = contact_mask(dist_map(helix), 8.0, 1)
    rng = np.random.default_rng(0)
    F = flip_contacts(C, 0.1, rng)
    assert np.array_equal(F, F.T)
    assert not F.diagonal().any()
    assert (F != C).sum() > 0


@pytest.mark.parametrize("seed", [0, 1])
def test_binary_recovery(helix, seed):
    D = dist_map(helix)
    C = contact_mask(D, 8.0, 1)
    lo, hi, W = binary_bounds(C, 8.0, bond=D[0, 1])
    rng = np.random.default_rng(seed)
    x0 = classical_mds(0.5 * (lo + np.where(np.isfinite(hi), hi, lo))).ravel()
    x0 = x0 + 0.3 * rng.normal(size=x0.size)
    res = LBFGS(maxit=2000, tol=1e-8).run(lambda x: stress(x, lo, W, hi), x0)
    assert res.f < 1e-3
    assert backbone_bounds(len(helix))[2].shape == W.shape
    assert violations(res.x.reshape(-1, 3), lo, hi, W, 0.1) == 0


def test_hand_tor(helix):
    from pfold.geometry.chirality import hand_tor

    assert hand_tor(helix) > 0
    assert hand_tor(helix * np.array([1.0, 1.0, -1.0])) < 0
