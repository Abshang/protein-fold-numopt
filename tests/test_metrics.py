import numpy as np

from pfold.metrics import d0, evaluate, lddt, superpose_scores


def rot(seed=0):
    Q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q


def test_d0():
    assert abs(d0(76) - 3.0813) < 1e-3
    assert d0(10) == 0.5


def test_identity_and_rigid(helix):
    tm, g = superpose_scores(helix, helix)
    assert tm > 0.999 and g == 1.0
    Y = helix @ rot() + np.array([3.0, -4.0, 5.0])
    tm, g = superpose_scores(Y, helix)
    assert tm > 0.999 and g > 0.999


def test_noise_ordering(helix):
    rng = np.random.default_rng(0)
    a = superpose_scores(helix + 0.5 * rng.normal(size=helix.shape), helix)
    b = superpose_scores(helix + 3.0 * rng.normal(size=helix.shape), helix)
    assert 1.0 > a[0] > b[0] and a[1] > b[1]


def test_partial_shift(helix):
    Y = helix.copy()
    Y[15:] += np.array([30.0, 0.0, 0.0])
    tm, g = superpose_scores(Y, helix)
    assert 0.4 < tm < 0.7
    assert 0.4 < g < 0.7


def test_random_low(helix):
    Y = np.random.default_rng(1).normal(size=helix.shape) * 10
    assert superpose_scores(Y, helix)[0] < 0.3


def test_lddt(helix):
    assert lddt(helix, helix) == 1.0
    assert lddt(helix * np.array([1.0, 1.0, -1.0]), helix) == 1.0
    r = lddt(helix, helix, per_res=True)
    assert r.shape == (len(helix),) and np.all(r == 1.0)
    Y = np.random.default_rng(2).normal(size=helix.shape) * 10
    assert lddt(Y, helix) < 0.3


def test_evaluate_mirror(helix):
    m = helix * np.array([1.0, 1.0, -1.0])
    e = evaluate(m, helix)
    assert e["rmsd"] < 1e-6 and e["tm"] > 0.999
