import numpy as np
from scipy.sparse.csgraph import shortest_path


def complete_sp(D, W):
    G = np.where(W, D, 0.0)
    S = shortest_path(G, method="D", directed=False)
    fin = np.isfinite(S)
    S[~fin] = S[fin].max()
    return S
