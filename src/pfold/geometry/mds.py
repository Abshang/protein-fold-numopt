import numpy as np


def classical_mds(D, dim=3):
    n = len(D)
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D**2) @ J
    w, V = np.linalg.eigh(B)
    k = np.argsort(w)[::-1][:dim]
    return V[:, k] * np.sqrt(np.clip(w[k], 0.0, None))
