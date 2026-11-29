import numpy as np


def hand(X):
    b = np.diff(X, axis=0)
    return float(np.sum(np.einsum("ij,ij->i", b[:-2], np.cross(b[1:-1], b[2:]))))
