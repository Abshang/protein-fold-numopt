from dataclasses import dataclass

import numpy as np

from .data.corrupt import add_noise, contact_mask, flip_contacts
from .data.pdb import dist_map
from .energy.bounds import binary_bounds
from .energy.stress import hess, resid, row, stress
from .geometry.complete import complete_sp
from .geometry.mds import classical_mds
from .optim import BFGS, CG, GD, LBFGS, LM, GaussNewton, Newton

OPTS = {
    "gd": GD,
    "cg": CG,
    "bfgs": BFGS,
    "lbfgs": LBFGS,
    "newton": Newton,
    "gn": GaussNewton,
    "lm": LM,
}


@dataclass
class Prob:
    D: np.ndarray
    W: np.ndarray
    hi: np.ndarray | None = None

    def fg(self, x):
        return stress(x, self.D, self.W, self.hi)

    def res(self, x):
        return resid(x, self.D, self.W, self.hi)

    def hs(self, x):
        return hess(x, self.D, self.W, self.hi)

    def row(self, X, i):
        return row(X, i, self.D, self.W, self.hi)

    def solve(self, opt, x0):
        if opt.kind == "ls":
            return opt.run(self.res, x0)
        if opt.kind == "hess":
            return opt.run(self.fg, x0, self.hs)
        return opt.run(self.fg, x0)


def make(X, scen, sigma=1.0, cut=8.0, flip=0.0, rng=None):
    rng = np.random.default_rng(0) if rng is None else rng
    D = dist_map(X)
    full = ~np.eye(len(X), dtype=bool)
    if scen == "full":
        return Prob(D, full)
    if scen == "noise":
        return Prob(add_noise(D, sigma, rng), full)
    C = contact_mask(D, cut, 1)
    if scen == "contact":
        return Prob(D, C)
    lo, hi, W = binary_bounds(flip_contacts(C, flip, rng), cut)
    return Prob(lo, W, hi)


def init(p, mode, rng):
    n = len(p.D)
    if mode == "random":
        s = np.sqrt(np.mean(p.D[p.W] ** 2) / 6.0)
        return rng.normal(size=3 * n) * s
    if p.hi is not None:
        fin = np.isfinite(p.hi)
        S = complete_sp(np.where(fin, 0.5 * (p.D + p.hi), 0.0), fin)
    else:
        S = p.D if p.W.sum() == n * (n - 1) else complete_sp(p.D, p.W)
    return classical_mds(S).ravel()
