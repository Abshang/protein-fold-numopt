import numpy as np

from .base import Optimizer, Result, Tracker
from .linesearch import wolfe


class BFGS(Optimizer):
    def run(self, fun, x0):
        n = x0.size
        eye = np.eye(n)
        x = x0.copy()
        f, g = fun(x)
        nfev = 1
        H = eye.copy()
        fresh = True
        tr = Tracker(self.snap)
        gn = np.linalg.norm(g)
        it = 0
        while True:
            tr.log(it, x, f, gn, nfev)
            st = self.stop(gn, it)
            if st:
                break
            p = -H @ g
            if g @ p >= 0:
                H, fresh, p = eye.copy(), True, -g
            a1 = min(1.0, 1.0 / gn) if fresh else 1.0
            a, fn, g_new, k = wolfe(fun, x, f, g, p, a1=a1)
            nfev += k
            it += 1
            if a <= 0.0 or fn >= f:
                if fresh:
                    st = "stall"
                    break
                H, fresh = eye.copy(), True
                continue
            s = a * p
            y = g_new - g
            sy = s @ y
            x, f, g = x + s, fn, g_new
            gn = np.linalg.norm(g)
            if sy > 1e-10 * np.linalg.norm(s) * np.linalg.norm(y):
                if fresh:
                    H = (sy / (y @ y)) * eye
                    fresh = False
                Hy = H @ y
                r = 1.0 / sy
                H = H - r * (np.outer(Hy, s) + np.outer(s, Hy))
                H = H + (r * r * (y @ Hy) + r) * np.outer(s, s)
        return Result(x, f, gn, it, nfev, tr.dump(), st)
