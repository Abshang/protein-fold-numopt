import numpy as np

from pfold.data.pdb import dist_map
from pfold.energy.stress import row
from pfold.geometry.chirality import fix_hand, hand_tor
from pfold.globalopt import anneal, basin_hop, multistart
from pfold.optim import LBFGS
from pfold.problem import init, make


def test_row_delta(helix):
    p = make(helix, "noise", 1.0, rng=np.random.default_rng(0))
    rng = np.random.default_rng(1)
    X = helix + rng.normal(size=helix.shape)
    f0 = p.fg(X.ravel())[0]
    Y = X.copy()
    Y[7] += rng.normal(size=3)
    f1 = p.fg(Y.ravel())[0]
    assert np.isclose(f1 - f0, row(Y, 7, p.D, p.W) - row(X, 7, p.D, p.W))


def test_row_delta_bounds(helix):
    p = make(helix, "binary")
    rng = np.random.default_rng(1)
    X = helix + rng.normal(size=helix.shape)
    f0 = p.fg(X.ravel())[0]
    Y = X.copy()
    Y[11] += rng.normal(size=3)
    f1 = p.fg(Y.ravel())[0]
    assert np.isclose(f1 - f0, p.row(Y, 11) - p.row(X, 11))


def loc_for(p):
    return lambda x: p.solve(LBFGS(maxit=500, tol=1e-6), x)


def test_multistart(helix):
    p = make(helix, "noise", 1.0, rng=np.random.default_rng(0))
    rng = np.random.default_rng(2)
    starts = [init(p, "random", rng) for _ in range(5)]
    g = multistart(loc_for(p), starts)
    fs = [r.f for r in g.runs]
    assert g.f == min(fs)
    assert all(b <= a for a, b in zip(g.hist["best"], g.hist["best"][1:]))


def test_basin_hop(helix):
    p = make(helix, "noise", 1.0, rng=np.random.default_rng(0))
    rng = np.random.default_rng(3)
    x0 = init(p, "random", rng)
    g = basin_hop(loc_for(p), x0, 5, 1.0, 1.0, rng)
    assert g.f <= g.hist["f"][0]
    assert len(g.hist["best"]) == 6
    assert all(b <= a for a, b in zip(g.hist["best"], g.hist["best"][1:]))


def test_anneal(helix):
    p = make(helix, "full")
    rng = np.random.default_rng(4)
    x0 = init(p, "random", rng)
    f0 = p.fg(x0)[0]
    g = anneal(p, x0, 300, 0.25 * f0, 2.5e-4 * f0, 4.0, rng)
    assert np.isclose(g.f, p.fg(g.x)[0])
    assert g.f < 0.5 * f0
    assert all(b <= a for a, b in zip(g.hist["best"], g.hist["best"][1:]))


def test_fix_hand(helix):
    m = helix * np.array([1.0, 1.0, -1.0])
    assert hand_tor(fix_hand(m)) > 0
    assert np.allclose(fix_hand(helix), helix)
    assert dist_map(fix_hand(m)).shape == (len(helix), len(helix))
