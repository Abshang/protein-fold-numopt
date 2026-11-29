import numpy as np

from .base import Optimizer, Result, Tracker
from .linesearch import backtrack


class GD(Optimizer):
    def run(self, fun, x0):
        x = x0.copy()
        f, g = fun(x)
        nfev = 1
        tr = Tracker(self.snap)
        gn = np.linalg.norm(g)
        it = 0
        while True:
            tr.log(it, x, f, gn, nfev)
            st = self.stop(gn, it)
            if st:
                break
            a, f, g_new, k = backtrack(fun, x, f, g, -g)
            x = x - a * g
            g = g_new
            gn = np.linalg.norm(g)
            nfev += k
            it += 1
        return Result(x, f, gn, it, nfev, tr.dump(), st)
