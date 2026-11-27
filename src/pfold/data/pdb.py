import numpy as np


def load_ca(path, chain=None):
    xyz = []
    with open(path) as fh:
        for ln in fh:
            if ln.startswith("ENDMDL"):
                break
            if not ln.startswith("ATOM"):
                continue
            if ln[12:16].strip() != "CA" or ln[16] not in " A":
                continue
            if chain is None:
                chain = ln[21]
            if ln[21] != chain:
                continue
            xyz.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    return np.array(xyz)


def dist_map(X):
    V = X[:, None, :] - X[None, :, :]
    return np.linalg.norm(V, axis=2)
