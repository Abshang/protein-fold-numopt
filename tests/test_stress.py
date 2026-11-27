import numpy as np

from pfold.data.pdb import dist_map
from pfold.energy.stress import stress


def test_grad_fd(helix):
    rng = np.random.default_rng(1)
    n = len(helix)
    D = dist_map(helix)
    W = np.ones((n, n), dtype=bool)
    x = rng.normal(size=3 * n) * 5
    _, g = stress(x, D, W)
    e = 1e-6
    gf = np.zeros_like(x)
    for i in range(len(x)):
        d = np.zeros_like(x)
        d[i] = e
        gf[i] = (stress(x + d, D, W)[0] - stress(x - d, D, W)[0]) / (2 * e)
    assert np.allclose(g, gf, rtol=1e-4, atol=1e-5)


def test_zero_at_truth(helix):
    n = len(helix)
    f, g = stress(helix.ravel(), dist_map(helix), np.ones((n, n), dtype=bool))
    assert f < 1e-20 and np.linalg.norm(g) < 1e-10
