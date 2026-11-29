import argparse
import time
from pathlib import Path

import numpy as np

from pfold.data.pdb import load_ca
from pfold.geometry.chirality import fix_hand
from pfold.geometry.kabsch import rmsd
from pfold.globalopt import anneal, basin_hop, multistart
from pfold.metrics import evaluate
from pfold.optim import LBFGS
from pfold.problem import init, make
from pfold.viz.export import aligned_frames, export_traj
from pfold.viz.plots import landscape


def err(x, X):
    return rmsd(fix_hand(x.reshape(-1, 3)), X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdb")
    ap.add_argument("--scen", default="contact", choices=["full", "noise", "contact", "binary"])
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--cut", type=float, default=8.0)
    ap.add_argument("--flip", type=float, default=0.0)
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--start", default="random", choices=["random", "mds"])
    ap.add_argument("--jit", type=float, default=2.0)
    ap.add_argument("--step", type=float, default=3.0)
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--nsw", type=int, default=1000)
    ap.add_argument("--t0", type=float, default=0.25)
    ap.add_argument("--tr", type=float, default=1e-3)
    ap.add_argument("--sstep", type=float, default=4.0)
    ap.add_argument("--maxit", type=int, default=3000)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iseed", type=int, default=1)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    X = load_ca(a.pdb)
    p = make(X, a.scen, a.sigma, a.cut, a.flip, np.random.default_rng(a.seed))
    rs = np.random.default_rng(a.iseed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{Path(a.pdb).stem}_{a.scen}_global"

    def loc(x):
        return p.solve(LBFGS(maxit=a.maxit, tol=a.tol), x)

    if a.start == "random":
        starts = [init(p, "random", rs) for _ in range(a.K)]
    else:
        x0 = init(p, "mds", rs)
        starts = [x0] + [x0 + a.jit * rs.normal(size=x0.size) for _ in range(a.K - 1)]
    ms = multistart(loc, starts)
    bh = basin_hop(loc, starts[0], a.K - 1, a.step, a.T, rs)
    f0 = p.fg(starts[0])[0]
    t0 = time.perf_counter()
    sa = anneal(p, starts[0], a.nsw, a.t0 * f0, a.t0 * f0 * a.tr, a.sstep, rs, snap=25)
    ts = time.perf_counter() - t0
    pol = loc(sa.x)
    ts_all = ts + pol.hist["t"][-1]

    fs = np.array([r.f for r in ms.runs])
    errs = np.array([err(r.x, X) for r in ms.runs])
    hit = int(np.sum(fs <= 1.01 * ms.f + 1e-9))
    print(f"{tag}: n={len(X)} K={a.K}")
    print(f"local minima: min={fs.min():.4g} median={np.median(fs):.4g} max={fs.max():.4g}; starts reaching best: {hit}/{a.K}")
    print(f"{'method':12s}{'stress':>12s}{'rmsd':>8s}{'tm':>7s}{'lddt':>7s}{'time':>8s}{'evals':>8s}")
    rows = [
        ("multistart", ms.f, ms.x, ms.hist["t"][-1], ms.hist["ev"][-1]),
        ("basin-hop", bh.f, bh.x, bh.hist["t"][-1], bh.hist["ev"][-1]),
        ("anneal+lbfgs", pol.f, pol.x, ts_all, a.nsw + pol.nfev),
    ]
    for nm, f, x, t, ev in rows:
        m = evaluate(x.reshape(-1, 3), X)
        print(f"{nm:12s}{f:12.4g}{m['rmsd']:8.2f}{m['tm']:7.3f}{m['lddt']:7.3f}{t:8.1f}{ev:8d}")

    curves = {
        "multistart": (ms.hist["t"], ms.hist["best"]),
        "basin-hop": (bh.hist["t"], bh.hist["best"]),
        "anneal": (sa.hist["t"] + [ts_all], sa.hist["best"] + [min(sa.f, pol.f)]),
    }
    landscape(ms, errs, curves, out / f"{tag}.png")
    for nm, g, fin in [("ms", ms, ms.x), ("bh", bh, bh.x), ("sa", sa, pol.x)]:
        xs = g.hist["xs"] + [fin]
        export_traj(out / f"{tag}_{nm}.json", aligned_frames(xs, fin, X), g.hist["best"], X)


if __name__ == "__main__":
    main()
