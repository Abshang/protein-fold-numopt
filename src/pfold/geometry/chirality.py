import numpy as np


def hand(X):
    b = np.diff(X, axis=0)
    return float(np.sum(np.einsum("ij,ij->i", b[:-2], np.cross(b[1:-1], b[2:]))))


FLIP = np.array([1.0, 1.0, -1.0])


def fix_hand(P):
    return P * FLIP if hand(P) < 0 else P
