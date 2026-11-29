import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Result:
    x: np.ndarray
    f: float
    gn: float
    nit: int
    nfev: int
    hist: dict = field(default_factory=dict)
    status: str = ""


class Tracker:
    def __init__(self, snap=0):
        self.snap = snap
        self.f, self.gn, self.nfev, self.t, self.xs = [], [], [], [], []
        self.t0 = time.perf_counter()

    def log(self, it, x, f, gn, nfev):
        self.f.append(f)
        self.gn.append(gn)
        self.nfev.append(nfev)
        self.t.append(time.perf_counter() - self.t0)
        if self.snap and it % self.snap == 0:
            self.xs.append(x.copy())

    def dump(self):
        return {"f": self.f, "gn": self.gn, "nfev": self.nfev, "t": self.t, "xs": self.xs}


class Optimizer:
    kind = "grad"

    def __init__(self, maxit=1000, tol=1e-6, snap=0):
        self.maxit = maxit
        self.tol = tol
        self.snap = snap

    def stop(self, gn, it):
        if gn < self.tol:
            return "tol"
        if it >= self.maxit:
            return "maxit"
        return ""

    def run(self, fun, x0):
        raise NotImplementedError
