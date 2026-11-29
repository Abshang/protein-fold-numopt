import time

import numpy as np

from .result import GResult


def anneal(prob, x0, nsw, T0, T1, step, rng, snap=0):
    t0 = time.perf_counter()
    X = x0.reshape(-1, 3).copy()
    n = len(X)
    f = prob.fg(X.ravel())[0]
    bf, bx = f, X.copy()
    h = {"f": [f], "best": [f], "t": [0.0], "ev": [0], "xs": [X.copy()]}
    for s in range(nsw):
        T = T0 * (T1 / T0) ** (s / max(nsw - 1, 1))
        st = max(step * np.sqrt(T / T0), 0.05)
        for i in rng.permutation(n):
            old = prob.row(X, i)
            xi = X[i].copy()
            X[i] = xi + st * rng.normal(size=3)
            dE = prob.row(X, i) - old
            if dE > 0 and rng.random() >= np.exp(-dE / T):
                X[i] = xi
        f = prob.fg(X.ravel())[0]
        if f < bf:
            bf, bx = f, X.copy()
        h["f"].append(f)
        h["best"].append(bf)
        h["t"].append(time.perf_counter() - t0)
        h["ev"].append(s + 1)
        if snap and (s + 1) % snap == 0:
            h["xs"].append(X.copy())
    return GResult(bx.ravel(), bf, h)
