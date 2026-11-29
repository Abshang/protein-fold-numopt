import time

import numpy as np

from .result import GResult


def basin_hop(loc, x0, nhop, step, T, rng, seg=0):
    t0 = time.perf_counter()
    cur = loc(x0)
    best, ev = cur, cur.nfev
    h = {"f": [cur.f], "best": [cur.f], "t": [time.perf_counter() - t0], "ev": [ev], "xs": [cur.x.copy()]}
    for _ in range(nhop):
        xn = cur.x.copy()
        if seg:
            s = rng.integers(0, xn.size // 3 - seg + 1)
            xn[3 * s : 3 * (s + seg)] += step * rng.normal(size=3 * seg)
        else:
            xn += step * rng.normal(size=xn.size)
        r = loc(xn)
        ev += r.nfev
        if r.f <= cur.f or rng.random() < np.exp(-(r.f - cur.f) / T):
            cur = r
        if r.f < best.f:
            best = r
            h["xs"].append(r.x.copy())
        h["f"].append(cur.f)
        h["best"].append(best.f)
        h["t"].append(time.perf_counter() - t0)
        h["ev"].append(ev)
    return GResult(best.x, best.f, h)
