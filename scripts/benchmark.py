import argparse
import csv
import glob
from pathlib import Path

import numpy as np

from pfold.data.pdb import load_ca
from pfold.metrics import evaluate
from pfold.problem import OPTS, init, make

CFG = {
    "full-random": ("full", {}, "random", False),
    "noise2-random": ("noise", {"sigma": 2.0}, "random", False),
    "noise2-mds": ("noise", {"sigma": 2.0}, "mds", False),
    "contact-mds": ("contact", {}, "mds", True),
    "binary-mds": ("binary", {}, "mds", True),
    "binary-flip2-mds": ("binary", {"flip": 0.02}, "mds", False),
}
KEYS = ("rmsd", "tm", "gdt", "lddt", "time", "nfev")


def ms(v, k):
    f = "{:.0f}" if k == "nfev" else "{:.3f}" if k != "rmsd" else "{:.2f}"
    return f"{f.format(np.mean(v))} ± {f.format(np.std(v))}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdbs", nargs="*")
    ap.add_argument("--cfg", default=",".join(CFG))
    ap.add_argument("--opts", default="lbfgs,lm")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--maxit", type=int, default=2000)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    pdbs = a.pdbs or sorted(glob.glob("data/raw/*.pdb"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs, fails = [], []
    for pdb in pdbs:
        X = load_ca(pdb)
        name = Path(pdb).stem
        for cn in a.cfg.split(","):
            scen, kw, ini, det = CFG[cn]
            for on in a.opts.split(","):
                for sd in range(1 if det else a.seeds):
                    p = make(X, scen, rng=np.random.default_rng(sd), **kw)
                    x0 = init(p, ini, np.random.default_rng(1000 + sd))
                    try:
                        r = p.solve(OPTS[on](maxit=a.maxit, tol=a.tol), x0)
                    except np.linalg.LinAlgError as e:
                        fails.append((name, cn, on, sd, repr(e)))
                        continue
                    m = evaluate(r.x.reshape(-1, 3), X)
                    m.update(time=r.hist["t"][-1], nfev=r.nfev)
                    runs.append((name, cn, on, sd, r.f, r.status, m))
                print(f"{name} {cn} {on} done", flush=True)

    for f in fails:
        print("FAILED", *f)
    with open(out / "benchmark_runs.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["protein", "config", "opt", "seed", "stress", "status", *KEYS])
        for nm, cn, on, sd, f, st, m in runs:
            w.writerow([nm, cn, on, sd, f, st, *[m[k] for k in KEYS]])

    groups = {}
    for nm, cn, on, sd, f, st, m in runs:
        groups.setdefault((nm, cn, on), []).append(m)
    lines = ["| protein | config | opt | runs | RMSD (A) | TM | GDT-TS | lDDT | time (s) | evals |", "|---|---|---|---|---|---|---|---|---|---|"]
    for (nm, cn, on), g in groups.items():
        cells = [ms([m[k] for m in g], k) for k in KEYS]
        lines.append(f"| {nm} | {cn} | {on} | {len(g)} | " + " | ".join(cells) + " |")
    (out / "benchmark.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
