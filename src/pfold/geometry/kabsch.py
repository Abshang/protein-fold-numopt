import numpy as np


def align(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    A, B = P - pc, Q - qc
    U, _, Vt = np.linalg.svd(A.T @ B)
    s = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1.0, 1.0, s]) @ Vt
    return A @ R + qc


def rmsd(P, Q):
    A = align(P, Q)
    return float(np.sqrt(np.mean(np.sum((A - Q) ** 2, axis=1))))


def best_chirality(P, Q):
    M = P * np.array([1.0, 1.0, -1.0])
    return M if rmsd(M, Q) < rmsd(P, Q) else P


def rmsd_mirror(P, Q):
    return rmsd(best_chirality(P, Q), Q)
