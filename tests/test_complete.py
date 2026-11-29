import numpy as np

from pfold.data.corrupt import contact_mask
from pfold.data.pdb import dist_map
from pfold.geometry.complete import complete_sp


def test_full_is_identity(helix):
    D = dist_map(helix)
    W = ~np.eye(len(D), dtype=bool)
    assert np.allclose(complete_sp(D, W), D)


def test_contact_upper_bound(helix):
    D = dist_map(helix)
    W = contact_mask(D, 8.0, 1)
    S = complete_sp(D, W)
    assert np.all(np.isfinite(S))
    assert np.all(S >= D - 1e-9)
