import argparse
from pathlib import Path

import numpy as np

from pfold.data.corrupt import add_noise, contact_mask, flip_contacts
from pfold.data.pdb import dist_map, load_ca
from pfold.energy.bounds import binary_bounds, violations
from pfold.energy.stress import hess, resid, stress
from pfold.geometry.chirality import hand
from pfold.geometry.complete import complete_sp
from pfold.geometry.kabsch import align, rmsd, rmsd_mirror
from pfold.geometry.mds import classical_mds
from pfold.optim import BFGS, CG, GD, LBFGS, LM, GaussNewton, Newton
from pfold.viz.export import export_traj
from pfold.viz.plots import convergence

OPTS = {"gd": GD, "cg": CG, "bfgs": BFGS, "lbfgs": LBFGS, "newton": Newton, "gn": GaussNewton, "lm": LM}
FLIP = np.array([1.0, 1.0, -1.0])


def setup(X, scen, sigma, cut, flip, rng):
    D = dist_map(X)
    full = ~np.eye(len(X), dtype=bool)
    if scen == "full":
        return D, full, None
    if scen == "noise":
        return add_noise(D, sigma, rng), full, None
    C = contact_mask(D, cut, 1)
    if scen == "contact":
        return D, C, None
    lo, hi, W = binary_bounds(flip_contacts(C, flip, rng), cut)
    return lo, W, hi


def init(Dt, W, hi, mode, rng):
    n = len(Dt)
    if mode == "random":
        s = np.sqrt(np.mean(Dt[W] ** 2) / 6.0)
        return rng.normal(size=3 * n) * s
    if hi is not None:
        fin = np.isfinite(hi)
        S = complete_sp(np.where(fin, 0.5 * (Dt + hi), 0.0), fin)
    else:
        S = Dt if W.sum() == n * (n - 1) else complete_sp(Dt, W)
    return classical_mds(S).ravel()


def solve(opt, Dt, W, hi, x0):
    if opt.kind == "ls":
        return opt.run(lambda x: resid(x, Dt, W, hi), x0)
    if opt.kind == "hess":
        return opt.run(lambda x: stress(x, Dt, W, hi), x0, lambda x: hess(x, Dt, W, hi))
    return opt.run(lambda x: stress(x, Dt, W, hi), x0)


def frames(xs, fin, X):
    P = fin.reshape(-1, 3)
    sg = FLIP if rmsd(P * FLIP, X) < rmsd(P, X) else 1.0
    return [align(f.reshape(-1, 3) * sg, X) for f in xs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdb")
    ap.add_argument("--scen", default="noise", choices=["full", "noise", "contact", "binary"])
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--cut", type=float, default=8.0)
    ap.add_argument("--flip", type=float, default=0.0)
    ap.add_argument("--init", default="mds", choices=["mds", "random"])
    ap.add_argument("--opts", default="gd,cg,bfgs,lbfgs,newton,gn,lm")
    ap.add_argument("--maxit", type=int, default=2000)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--snap", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iseed", type=int, default=None)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    rng_i = np.random.default_rng(a.seed if a.iseed is None else a.iseed)
    X = load_ca(a.pdb)
    Dt, W, hi = setup(X, a.scen, a.sigma, a.cut, a.flip, rng)
    x0 = init(Dt, W, hi, a.init, rng_i)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{Path(a.pdb).stem}_{a.scen}_{a.init}"

    print(f"{tag}: n={len(X)} pairs={int(W.sum()) // 2} init rmsd={rmsd_mirror(x0.reshape(-1, 3), X):.2f}")
    if hi is not None:
        print(f"native: violations={violations(X, Dt, hi, W, 0.1)} stress={stress(X.ravel(), Dt, W, hi)[0]:.4g}")
    print(f"native hand={'+' if hand(X) > 0 else '-'}")
    print(f"{'opt':8s}{'stress':>12s}{'gnorm':>12s}{'nit':>7s}{'nfev':>8s}{'time':>8s}{'rmsd':>8s}  hand  status")
    res = {}
    for nm in a.opts.split(","):
        r = solve(OPTS[nm](maxit=a.maxit, tol=a.tol, snap=a.snap), Dt, W, hi, x0)
        res[nm] = r
        e = rmsd_mirror(r.x.reshape(-1, 3), X)
        print(f"{nm:8s}{r.f:12.4g}{r.gn:12.3g}{r.nit:7d}{r.nfev:8d}{r.hist['t'][-1]:8.2f}{e:8.2f}  {'+' if hand(r.x.reshape(-1, 3)) > 0 else '-':>4s}  {r.status}")
        fr = frames(r.hist["xs"] + [r.x], r.x, X)
        export_traj(out / f"{tag}_{nm}.json", fr, r.hist["f"], X)
    convergence(res, out / f"{tag}.png")


if __name__ == "__main__":
    main()
