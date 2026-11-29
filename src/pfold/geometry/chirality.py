import numpy as np

FLIP = np.array([1.0, 1.0, -1.0])


def hand(X):
    b = np.diff(X, axis=0)
    return float(np.sum(np.einsum("ij,ij->i", b[:-2], np.cross(b[1:-1], b[2:]))))


def torsions(X):
    b = np.diff(X, axis=0)
    b1, b2, b3 = b[:-2], b[1:-1], b[2:]
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    y = np.linalg.norm(b2, axis=1) * np.einsum("ij,ij->i", b1, n2)
    return np.arctan2(y, np.einsum("ij,ij->i", n1, n2))


def hand_tor(X, w=2.0 * np.pi / 3.0):
    t = torsions(X)
    return int(np.sum((t > 0) & (t < w)) - np.sum((t < 0) & (t > -w)))


def fix_hand(P):
    return P * FLIP if hand_tor(P) < 0 else P
