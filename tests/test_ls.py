import numpy as np
import pytest

from pfold.data.pdb import dist_map
from pfold.energy.stress import hess, resid, stress
from pfold.geometry.kabsch import rmsd_mirror
from pfold.optim import LM, GaussNewton, Newton


def rosen_r(x):
    r = np.array([10.0 * (x[1] - x[0] ** 2), 1.0 - x[0]])
    J = np.array([[-20.0 * x[0], 10.0], [-1.0, 0.0]])
    return r, J


def rosen_fg(x):
    r, J = rosen_r(x)
    return r @ r, 2.0 * J.T @ r


def rosen_h(x):
    return np.array(
        [[1200.0 * x[0] ** 2 - 400.0 * x[1] + 2.0, -400.0 * x[0]], [-400.0 * x[0], 200.0]]
    )


def prob(helix, seed=1):
    rng = np.random.default_rng(seed)
    n = len(helix)
    D = dist_map(helix)
    W = ~np.eye(n, dtype=bool)
    return D, W, rng.normal(size=3 * n) * 4.0


def test_resid_matches_stress(helix):
    D, W, x = prob(helix)
    f, g = stress(x, D, W)
    r, J = resid(x, D, W)
    assert np.isclose(r @ r, f)
    assert np.allclose(2.0 * J.T @ r, g)


def test_hess_fd(helix):
    D, W, x = prob(helix)
    H = hess(x, D, W)
    e = 1e-6
    Hf = np.zeros_like(H)
    for i in range(len(x)):
        d = np.zeros_like(x)
        d[i] = e
        Hf[:, i] = (stress(x + d, D, W)[1] - stress(x - d, D, W)[1]) / (2 * e)
    assert np.allclose(H, H.T)
    assert np.allclose(H, Hf, rtol=1e-4, atol=1e-5)


def test_hess_rigid_null(helix):
    D, W, x = prob(helix)
    H = hess(x, D, W)
    t = np.tile([1.0, 0.0, 0.0], len(helix))
    assert np.linalg.norm(H @ t) < 1e-8


def test_rosen_ls():
    for opt in (GaussNewton(tol=1e-10), LM(tol=1e-10)):
        res = opt.run(rosen_r, np.array([-1.2, 1.0]))
        assert np.linalg.norm(res.x - 1.0) < 1e-6


def test_rosen_newton():
    res = Newton(tol=1e-10).run(rosen_fg, np.array([-1.2, 1.0]), rosen_h)
    assert np.linalg.norm(res.x - 1.0) < 1e-6


@pytest.mark.parametrize("name", ["gn", "lm", "newton"])
def test_stress_recovery(name, helix):
    rng = np.random.default_rng(3)
    n = len(helix)
    D = dist_map(helix)
    W = ~np.eye(n, dtype=bool)
    x0 = helix.ravel() + 0.5 * rng.normal(size=3 * n)
    if name == "newton":
        res = Newton(maxit=200, tol=1e-8).run(
            lambda x: stress(x, D, W), x0, lambda x: hess(x, D, W)
        )
    else:
        opt = GaussNewton(maxit=200, tol=1e-8) if name == "gn" else LM(maxit=200, tol=1e-8)
        res = opt.run(lambda x: resid(x, D, W), x0)
    assert rmsd_mirror(res.x.reshape(-1, 3), helix) < 0.05


def test_lm_zero_damping(helix):
    D, W, x = prob(helix)
    res = LM(lam=0.0, maxit=100, tol=1e-8).run(lambda z: resid(z, D, W), x)
    assert np.all(np.isfinite(res.x)) and res.f < stress(x, D, W)[0]


def test_lm_binary_regression(helix):
    from pfold.problem import init, make

    p = make(helix, "binary", rng=np.random.default_rng(252), flip=0.03)
    x0 = init(p, "mds", np.random.default_rng(1252))
    res = LM(maxit=2000, tol=1e-6).run(p.res, x0)
    assert np.all(np.isfinite(res.x)) and res.f <= p.fg(x0)[0]
