import itertools

import numpy as np

from pfold.data.pdb import dist_map
from pfold.energy.stress import stress
from pfold.optim import GD


def test_gd_decreases(helix):
    rng = np.random.default_rng(2)
    n = len(helix)
    D = dist_map(helix)
    W = np.ones((n, n), dtype=bool)
    x0 = rng.normal(size=3 * n) * 5
    res = GD(maxit=500, tol=1e-6).run(lambda x: stress(x, D, W), x0)
    f = res.hist["f"]
    assert f[-1] < f[0]
    assert all(b <= a + 1e-12 for a, b in itertools.pairwise(f))
