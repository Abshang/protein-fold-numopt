import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve

from .base import Optimizer, Result, Tracker
from .linesearch import backtrack


def newton_step(H, g, beta=1e-8):
    eye = np.eye(len(g))
    tau = beta * max(H.diagonal().mean(), 1e-12)
    while True:
        try:
            c = cho_factor(H + tau * eye)
            return -cho_solve(c, g)
        except LinAlgError:
            tau *= 10.0


class Newton(Optimizer):
    kind = "hess"

    def run(self, fun, x0, hess):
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
            p = newton_step(hess(x), g)
            a, fn, g_new, k = backtrack(fun, x, f, g, p)
            nfev += k
            it += 1
            if fn >= f:
                st = "stall"
                break
            x, f, g = x + a * p, fn, g_new
            gn = np.linalg.norm(g)
        return Result(x, f, gn, it, nfev, tr.dump(), st)
