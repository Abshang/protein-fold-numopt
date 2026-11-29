import argparse
from pathlib import Path

import numpy as np

from pfold.data.pdb import load_ca
from pfold.energy.bounds import violations
from pfold.geometry.chirality import fix_hand, hand_tor
from pfold.geometry.kabsch import rmsd
from pfold.metrics import evaluate
from pfold.problem import OPTS, init, make
from pfold.viz.export import aligned_frames, export_traj
from pfold.viz.plots import convergence


def err(x, X):
    return rmsd(fix_hand(x.reshape(-1, 3)), X)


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
    p = make(X, a.scen, a.sigma, a.cut, a.flip, rng)
    x0 = init(p, a.init, rng_i)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{Path(a.pdb).stem}_{a.scen}_{a.init}"

    print(f"{tag}: n={len(X)} pairs={int(p.W.sum()) // 2} init rmsd={err(x0, X):.2f}")
    if p.hi is not None:
        print(f"native: violations={violations(X, p.D, p.hi, p.W, 0.1)} stress={p.fg(X.ravel())[0]:.4g}")
    print(f"native hand={'+' if hand_tor(X) >= 0 else '-'}")
    print(f"{'opt':8s}{'stress':>12s}{'gnorm':>12s}{'nit':>7s}{'nfev':>8s}{'time':>8s}{'rmsd':>8s}{'tm':>7s}{'lddt':>7s}  hand  status")
    res = {}
    for nm in a.opts.split(","):
        r = p.solve(OPTS[nm](maxit=a.maxit, tol=a.tol, snap=a.snap), x0)
        res[nm] = r
        h = "+" if hand_tor(r.x.reshape(-1, 3)) >= 0 else "-"
        m = evaluate(r.x.reshape(-1, 3), X)
        print(
            f"{nm:8s}{r.f:12.4g}{r.gn:12.3g}{r.nit:7d}{r.nfev:8d}{r.hist['t'][-1]:8.2f}"
            f"{m['rmsd']:8.2f}{m['tm']:7.3f}{m['lddt']:7.3f}  {h:>4s}  {r.status}"
        )
        fr = aligned_frames(r.hist["xs"] + [r.x], r.x, X)
        export_traj(out / f"{tag}_{nm}.json", fr, r.hist["f"], X)
    convergence(res, out / f"{tag}.png")


if __name__ == "__main__":
    main()
