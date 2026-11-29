import numpy as np

from .base import Optimizer, Result, Tracker
from .linesearch import backtrack


class GaussNewton(Optimizer):
    kind = "ls"

    def run(self, fun, x0):
        last = []

        def fg(z):
            r, J = fun(z)
            last[:] = [r, J]
            return r @ r, 2.0 * (J.T @ r)

        x = x0.copy()
        f, g = fg(x)
        r, J = last
        nfev = 1
        tr = Tracker(self.snap)
        gn = np.linalg.norm(g)
        it = 0
        while True:
            tr.log(it, x, f, gn, nfev)
            st = self.stop(gn, it)
            if st:
                break
            p = np.linalg.lstsq(J, -r, rcond=1e-10)[0]
            a, fn, g_new, k = backtrack(fg, x, f, g, p)
            nfev += k
            it += 1
            if fn >= f:
                st = "stall"
                break
            x, f, g = x + a * p, fn, g_new
            r, J = last
            gn = np.linalg.norm(g)
        return Result(x, f, gn, it, nfev, tr.dump(), st)
