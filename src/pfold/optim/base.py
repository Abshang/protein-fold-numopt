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


class Tracker:
    def __init__(self, snap=0):
        self.snap = snap
        self.f, self.gn, self.nfev, self.xs = [], [], [], []

    def log(self, it, x, f, gn, nfev):
        self.f.append(f)
        self.gn.append(gn)
        self.nfev.append(nfev)
        if self.snap and it % self.snap == 0:
            self.xs.append(x.copy())

    def dump(self):
        return {"f": self.f, "gn": self.gn, "nfev": self.nfev, "xs": self.xs}


class Optimizer:
    def __init__(self, maxit=1000, tol=1e-6, snap=0):
        self.maxit = maxit
        self.tol = tol
        self.snap = snap

    def run(self, fun, x0):
        raise NotImplementedError
