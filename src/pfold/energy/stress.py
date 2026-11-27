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
