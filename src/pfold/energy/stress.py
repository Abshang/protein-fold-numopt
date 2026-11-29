import numpy as np


def target(d, D, hi):
    return D if hi is None else np.clip(d, D, hi)


def stress(x, D, W, hi=None):
    X = x.reshape(-1, 3)
    V = X[:, None, :] - X[None, :, :]
    d = np.linalg.norm(V, axis=2)
    np.fill_diagonal(d, 1.0)
    e = d - target(d, D, hi)
    R = W * e
    np.fill_diagonal(R, 0.0)
    f = 0.5 * np.sum(R * e)
    C = 2.0 * R / d
    g = np.einsum("ij,ijk->ik", C, V)
    return f, g.ravel()


def resid(x, D, W, hi=None):
    X = x.reshape(-1, 3)
    i, j = np.nonzero(np.triu(W, 1))
    V = X[i] - X[j]
    d = np.linalg.norm(V, axis=1)
    U = V / d[:, None]
    if hi is None:
        e, a = d - D[i, j], 1.0
    else:
        e = d - np.clip(d, D[i, j], hi[i, j])
        a = (e != 0).astype(float)
    sw = np.sqrt(W[i, j] * 1.0)
    U = U * (sw * a)[:, None]
    k = np.arange(len(i))
    J = np.zeros((len(i), len(X), 3))
    J[k, i] = U
    J[k, j] = -U
    return sw * e, J.reshape(len(i), -1)


def hess(x, D, W, hi=None):
    X = x.reshape(-1, 3)
    n = len(X)
    V = X[:, None, :] - X[None, :, :]
    d = np.linalg.norm(V, axis=2)
    np.fill_diagonal(d, 1.0)
    U = V / d[..., None]
    q = target(d, D, hi) / d
    act = 1.0 if hi is None else ((d < D) | (d > hi)).astype(float)
    c = 2.0 * W * act * (1.0 - np.eye(n))
    UU = U[..., :, None] * U[..., None, :]
    M = c[..., None, None] * (q[..., None, None] * UU + (1.0 - q)[..., None, None] * np.eye(3))
    H = -M.transpose(0, 2, 1, 3)
    idx = np.arange(n)
    H[idx, :, idx, :] += M.sum(axis=1)
    return H.reshape(3 * n, 3 * n)


def row(X, i, D, W, hi=None):
    d = np.linalg.norm(X - X[i], axis=1)
    d[i] = 1.0
    t = D[i] if hi is None else np.clip(d, D[i], hi[i])
    w = W[i] * 1.0
    w[i] = 0.0
    return float(w @ (d - t) ** 2)
