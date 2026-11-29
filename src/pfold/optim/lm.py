import numpy as np

from .base import Optimizer, Result, Tracker


def damped(A, g, lam, eye):
    while lam < 1e16:
        try:
            return np.linalg.solve(A + lam * eye, -g), lam
        except np.linalg.LinAlgError:
            lam *= 10.0
    return None, lam


class LM(Optimizer):
    kind = "ls"

    def __init__(self, lam=1e-3, floor=1e-10, **kw):
        super().__init__(**kw)
        self.lam = lam
        self.floor = floor

    def run(self, fun, x0):
        x = x0.copy()
        r, J = fun(x)
        nfev = 1
        f = r @ r
        Jr = J.T @ r
        A = J.T @ J
        eye = np.eye(len(x))
        lam = self.lam * A.diagonal().max()
        nu = 2.0
        tr = Tracker(self.snap)
        gn = 2.0 * np.linalg.norm(Jr)
        it = 0
        while True:
            tr.log(it, x, f, gn, nfev)
            st = self.stop(gn, it)
            if st:
                break
            lam = max(lam, self.floor * A.diagonal().max())
            p, lam = damped(A, Jr, lam, eye)
            it += 1
            if p is None or np.linalg.norm(p) <= 1e-14 * (1.0 + np.linalg.norm(x)):
                st = "stall"
                break
            rn, Jn = fun(x + p)
            nfev += 1
            fn = rn @ rn
            pred = -(2.0 * p @ Jr + p @ A @ p)
            rho = (f - fn) / pred if pred > 0 else -1.0
            if rho > 0:
                x, r, J, f = x + p, rn, Jn, fn
                Jr = J.T @ r
                A = J.T @ J
                gn = 2.0 * np.linalg.norm(Jr)
                lam *= max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)
                nu = 2.0
            else:
                lam *= nu
                nu *= 2.0
                if lam > 1e16:
                    st = "stall"
                    break
        return Result(x, f, gn, it, nfev, tr.dump(), st)
