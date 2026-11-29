import numpy as np

from .base import Optimizer, Result, Tracker
from .linesearch import wolfe


class CG(Optimizer):
    def __init__(self, beta="pr", **kw):
        super().__init__(**kw)
        self.beta = beta

    def run(self, fun, x0):
        n = x0.size
        x = x0.copy()
        f, g = fun(x)
        nfev = 1
        p = -g
        new = True
        a = d_prev = 0.0
        tr = Tracker(self.snap)
        gn = np.linalg.norm(g)
        it = 0
        while True:
            tr.log(it, x, f, gn, nfev)
            st = self.stop(gn, it)
            if st:
                break
            if (it and it % n == 0) or g @ p >= 0:
                p, new = -g, True
            d = g @ p
            a1 = min(1.0, 1.0 / gn) if new else a * d_prev / d
            a, fn, g_new, k = wolfe(fun, x, f, g, p, a1=a1, c2=0.1)
            nfev += k
            it += 1
            if a <= 0.0 or fn >= f:
                if new:
                    st = "stall"
                    break
                p, new = -g, True
                continue
            if self.beta == "fr":
                b = (g_new @ g_new) / (g @ g)
            else:
                b = max(0.0, g_new @ (g_new - g) / (g @ g))
            x = x + a * p
            p = -g_new + b * p
            d_prev = d
            f, g = fn, g_new
            gn = np.linalg.norm(g)
            new = False
        return Result(x, f, gn, it, nfev, tr.dump(), st)
