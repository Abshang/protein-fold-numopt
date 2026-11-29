import argparse
import glob

import numpy as np

from pfold.data.pdb import load_ca
from pfold.geometry.chirality import FLIP, fix_hand, hand, hand_tor, torsions
from pfold.geometry.kabsch import rmsd, rmsd_mirror
from pfold.optim import LBFGS
from pfold.problem import init, make


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdbs", nargs="*")
    ap.add_argument("--sigma", type=float, default=2.0)
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    for pdb in a.pdbs or sorted(glob.glob("data/raw/*.pdb")):
        X = load_ca(pdb)
        t = torsions(X)
        print(f"{pdb}: n={len(X)} native vol-sum={hand(X):.1f} tors-score={hand_tor(X)} of {len(t)}")
        print(f"{'seed':>5s}{'rmsd_vol':>10s}{'rmsd_tor':>10s}{'rmsd_best':>10s}{'vol':>10s}{'tor':>6s}")
        for sd in range(a.seeds):
            p = make(X, "noise", sigma=a.sigma, rng=np.random.default_rng(sd))
            x0 = init(p, "random", np.random.default_rng(1000 + sd))
            P = p.solve(LBFGS(maxit=2000, tol=1e-6), x0).x.reshape(-1, 3)
            Pt = fix_hand(P)
            Pv = P if hand(P) >= 0 else P * FLIP
            print(f"{sd:5d}{rmsd(Pv, X):10.2f}{rmsd(Pt, X):10.2f}{rmsd_mirror(P, X):10.2f}{hand(P):10.1f}{hand_tor(P):6d}")


if __name__ == "__main__":
    main()
