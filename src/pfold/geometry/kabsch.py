import numpy as np


def fit(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    s = np.sign(np.linalg.det(U @ Vt))
    return U @ np.diag([1.0, 1.0, s]) @ Vt, pc, qc


def apply(P, R, pc, qc):
    return (P - pc) @ R + qc


def align(P, Q):
    return apply(P, *fit(P, Q))


def rmsd(P, Q):
    A = align(P, Q)
    return float(np.sqrt(np.mean(np.sum((A - Q) ** 2, axis=1))))


def best_chirality(P, Q):
    M = P * np.array([1.0, 1.0, -1.0])
    return M if rmsd(M, Q) < rmsd(P, Q) else P


def rmsd_mirror(P, Q):
    return rmsd(best_chirality(P, Q), Q)
