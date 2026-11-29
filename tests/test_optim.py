import numpy as np
import pytest

from pfold.data.pdb import dist_map
from pfold.energy.stress import stress
from pfold.geometry.kabsch import rmsd_mirror
from pfold.optim import BFGS, CG, LBFGS
from pfold.optim.linesearch import wolfe


def rosen(x):
    f = 100.0 * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2
    g = np.array([-400.0 * x[0] * (x[1] - x[0] ** 2) - 2.0 * (1.0 - x[0]), 200.0 * (x[1] - x[0] ** 2)])
    return f, g


def quad(n=20, seed=0):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    A = Q @ np.diag(np.linspace(1.0, 100.0, n)) @ Q.T
    b = rng.normal(size=n)
    return A, b, np.linalg.solve(A, b)


def make(name):
    return {
        "cg_pr": lambda: CG(maxit=2000, tol=1e-8),
        "cg_fr": lambda: CG(beta="fr", maxit=2000, tol=1e-8),
        "bfgs": lambda: BFGS(maxit=2000, tol=1e-8),
        "lbfgs": lambda: LBFGS(maxit=2000, tol=1e-8),
    }[name]()


def test_wolfe_conditions():
    x = np.array([-1.2, 1.0])
    f0, g0 = rosen(x)
    p = -g0
    a, f, g, _ = wolfe(rosen, x, f0, g0, p)
    d0 = g0 @ p
    assert a > 0
    assert f <= f0 + 1e-4 * a * d0
    assert abs(g @ p) <= -0.9 * d0


@pytest.mark.parametrize("name", ["cg_pr", "cg_fr", "bfgs", "lbfgs"])
def test_quadratic(name):
    A, b, xs = quad()

    def fun(x):
        return 0.5 * x @ A @ x - b @ x, A @ x - b

    res = make(name).run(fun, np.zeros(len(b)))
    assert np.linalg.norm(res.x - xs) < 1e-6


@pytest.mark.parametrize("name", ["cg_pr", "bfgs", "lbfgs"])
def test_rosenbrock(name):
    res = make(name).run(rosen, np.array([-1.2, 1.0]))
    assert np.linalg.norm(res.x - 1.0) < 1e-4


@pytest.mark.parametrize("name", ["cg_pr", "bfgs", "lbfgs"])
def test_stress_recovery(name, helix):
    rng = np.random.default_rng(3)
    n = len(helix)
    D = dist_map(helix)
    W = ~np.eye(n, dtype=bool)
    x0 = helix.ravel() + 0.5 * rng.normal(size=3 * n)
    res = make(name).run(lambda x: stress(x, D, W), x0)
    assert rmsd_mirror(res.x.reshape(-1, 3), helix) < 0.05
