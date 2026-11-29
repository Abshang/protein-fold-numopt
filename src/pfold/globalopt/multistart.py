import time

from .result import GResult


def multistart(loc, starts):
    t0 = time.perf_counter()
    h = {"f": [], "best": [], "t": [], "ev": [], "xs": []}
    runs, best, ev = [], None, 0
    for x0 in starts:
        r = loc(x0)
        runs.append(r)
        ev += r.nfev
        if best is None or r.f < best.f:
            best = r
            h["xs"].append(r.x.copy())
        h["f"].append(r.f)
        h["best"].append(best.f)
        h["t"].append(time.perf_counter() - t0)
        h["ev"].append(ev)
    return GResult(best.x, best.f, h, runs)
