import numpy as np


def sep_matrix(n):
    idx = np.arange(n)
    return np.abs(idx[:, None] - idx[None, :])


def backbone_bounds(n, bond=3.8, ang=(5.0, 7.4), vdw=4.0):
    sep = sep_matrix(n)
    lo = np.full((n, n), vdw)
    hi = np.full((n, n), np.inf)
    lo[sep == 1] = hi[sep == 1] = bond
    lo[sep == 2], hi[sep == 2] = ang
    return lo, hi, sep > 0


def binary_bounds(C, cut=8.0, **kw):
    lo, hi, W = backbone_bounds(len(C), **kw)
    far = sep_matrix(len(C)) >= 3
    hi[C & far] = cut
    lo[~C & far] = cut
    return lo, hi, W


def violations(X, lo, hi, W, tol=0.0):
    d = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    bad = W & ((d < lo - tol) | (d > hi + tol))
    return int(np.triu(bad, 1).sum())
