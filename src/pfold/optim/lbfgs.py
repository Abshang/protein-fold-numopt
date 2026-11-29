import numpy as np

from .base import Optimizer, Result, Tracker
from .linesearch import wolfe


def two_loop(g, S, Y, R):
    q = g.copy()
    al = []
    for s, y, r in zip(reversed(S), reversed(Y), reversed(R)):
        a = r * (s @ q)
        al.append(a)
        q -= a * y
    q *= (S[-1] @ Y[-1]) / (Y[-1] @ Y[-1])
    for s, y, r, a in zip(S, Y, R, reversed(al)):
        b = r * (y @ q)
        q += (a - b) * s
    return -q


class LBFGS(Optimizer):
    def __init__(self, m=10, **kw):
        super().__init__(**kw)
        self.m = m

    def run(self, fun, x0):
        x = x0.copy()
        f, g = fun(x)
        nfev = 1
        S, Y, R = [], [], []
        tr = Tracker(self.snap)
        gn = np.linalg.norm(g)
        it = 0
        while True:
            tr.log(it, x, f, gn, nfev)
            st = self.stop(gn, it)
            if st:
                break
            p = two_loop(g, S, Y, R) if S else -g
            if g @ p >= 0:
                S, Y, R, p = [], [], [], -g
            a1 = 1.0 if S else min(1.0, 1.0 / gn)
            a, fn, g_new, k = wolfe(fun, x, f, g, p, a1=a1)
            nfev += k
            it += 1
            if a <= 0.0 or fn >= f:
                if not S:
                    st = "stall"
                    break
                S, Y, R = [], [], []
                continue
            s = a * p
            y = g_new - g
            sy = s @ y
            x, f, g = x + s, fn, g_new
            gn = np.linalg.norm(g)
            if sy > 1e-10 * np.linalg.norm(s) * np.linalg.norm(y):
                S.append(s)
                Y.append(y)
                R.append(1.0 / sy)
                if len(S) > self.m:
                    S.pop(0)
                    Y.pop(0)
                    R.pop(0)
        return Result(x, f, gn, it, nfev, tr.dump(), st)
