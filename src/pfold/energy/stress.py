import numpy as np


def stress(x, D, W):
    X = x.reshape(-1, 3)
    V = X[:, None, :] - X[None, :, :]
    d = np.linalg.norm(V, axis=2)
    np.fill_diagonal(d, 1.0)
    R = W * (d - D)
    np.fill_diagonal(R, 0.0)
    f = 0.5 * np.sum(R * (d - D))
    C = 2.0 * R / d
    g = np.einsum("ij,ijk->ik", C, V)
    return f, g.ravel()


def resid(x, D, W):
    X = x.reshape(-1, 3)
    i, j = np.nonzero(np.triu(W, 1))
    V = X[i] - X[j]
    d = np.linalg.norm(V, axis=1)
    U = V / d[:, None]
    k = np.arange(len(i))
    J = np.zeros((len(i), len(X), 3))
    J[k, i] = U
    J[k, j] = -U
    return d - D[i, j], J.reshape(len(i), -1)


def hess(x, D, W):
    X = x.reshape(-1, 3)
    n = len(X)
    V = X[:, None, :] - X[None, :, :]
    d = np.linalg.norm(V, axis=2)
    np.fill_diagonal(d, 1.0)
    U = V / d[..., None]
    q = D / d
    c = 2.0 * W * (1.0 - np.eye(n))
    UU = U[..., :, None] * U[..., None, :]
    M = c[..., None, None] * (q[..., None, None] * UU + (1.0 - q)[..., None, None] * np.eye(3))
    H = -M.transpose(0, 2, 1, 3)
    idx = np.arange(n)
    H[idx, :, idx, :] += M.sum(axis=1)
    return H.reshape(3 * n, 3 * n)
