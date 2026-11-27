import numpy as np

from pfold.data.pdb import dist_map
from pfold.geometry.kabsch import rmsd, rmsd_mirror
from pfold.geometry.mds import classical_mds


def test_rmsd_rigid(helix):
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    Y = helix @ Q + np.array([5.0, -2.0, 1.0])
    assert rmsd(Y, helix) < 1e-8


def test_mds_recovers(helix):
    X = classical_mds(dist_map(helix))
    assert rmsd_mirror(X, helix) < 1e-6
