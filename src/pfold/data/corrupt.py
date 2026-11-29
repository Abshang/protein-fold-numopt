import numpy as np


def add_noise(D, sigma, rng):
    N = np.triu(rng.normal(0.0, sigma, D.shape), 1)
    E = np.abs(D + N + N.T)
    np.fill_diagonal(E, 0.0)
    return E


def contact_mask(D, cut=8.0, gap=3):
    idx = np.arange(len(D))
    far = np.abs(idx[:, None] - idx[None, :]) >= gap
    W = (D < cut) & far
    np.fill_diagonal(W, False)
    return W


def random_mask(n, keep, rng):
    M = np.triu(rng.random((n, n)) < keep, 1)
    return M | M.T


def flip_contacts(C, p, rng):
    F = np.triu(rng.random(C.shape) < p, 1)
    return C ^ (F | F.T)
