# protein-fold-numopt

Reconstructing the 3D structure of a protein from inter-residue distance information
using numerical optimization, implemented from scratch.

Modern predictors (AlphaFold, trRosetta) first predict distances between residues, then turn
them into a potential and minimize it with quasi-Newton methods such as L-BFGS. This project
studies that minimization stage: how different optimizers behave on it, where they fail,
and how to fix it.

Course project for Numerical Analysis Fundamentals, Ferdowsi University of Mashhad.

## Pipeline

1. Load Ca coordinates of small proteins from the PDB and build the distance map
2. Corrupt it: noise, contact-only (< 8 A), missing entries
3. Initialize coordinates with classical MDS
4. Minimize the stress/energy with GD, CG, Newton, Gauss-Newton, LM, BFGS, L-BFGS
5. Escape local minima: multi-start, simulated annealing, basin hopping
6. Evaluate with RMSD (Kabsch), TM-score, GDT, lDDT
7. Visualize the folding trajectory in an interactive dashboard (`web/`)

## Layout

```
src/pfold/
  data/       PDB parsing, distance maps, corruption models
  geometry/   Kabsch alignment, classical MDS
  energy/     stress, bonded terms, steric terms (value + gradient)
  optim/      line search and optimizers
  globalopt/  multi-start, annealing, basin hopping
  viz/        plotting and trajectory export
tests/        unit tests, gradient checks
scripts/      fetch_pdb.py, run_experiment.py
experiments/  experiment configs
notebooks/    exploration
web/          interactive dashboard
docs/         roadmap, report
```

## Setup

```
python -m venv .venv && source .venv/bin/activate
make install
make test
python scripts/fetch_pdb.py 1UBQ
```

## Experiments

```
python scripts/run_experiment.py data/raw/1UBQ.pdb --scen noise --sigma 1.0 --init mds
python scripts/run_experiment.py data/raw/1UBQ.pdb --scen full --init random
python scripts/run_experiment.py data/raw/1UBQ.pdb --scen contact --cut 8
python scripts/run_experiment.py data/raw/1UBQ.pdb --scen binary --cut 8 --flip 0.02
```

Scenarios: `full`, `noise`, `contact` (true distances of contacts only), `binary` (only the 0/1 contact map
plus backbone bounds: bond, virtual angle, excluded volume; `--flip` randomly corrupts contacts). Inits: `mds`, `random`.
Outputs in `results/`: a convergence plot and one trajectory JSON per optimizer.

Global optimization (many local minima, e.g. `contact` from random starts):

```
python scripts/run_global.py data/raw/1UBQ.pdb --scen contact --K 30
```

Compares multi-start L-BFGS, basin hopping and simulated annealing (+ L-BFGS polish).
RMSD is always computed after fixing handedness with the sign of the signed volume.

## Benchmark

```
python scripts/benchmark.py --seeds 5
```

Runs every protein in `data/raw` over six configurations and two optimizers, and writes
`results/benchmark.md` (mean ± std table) and `results/benchmark_runs.csv`.
Metrics (all after fixing handedness): RMSD, TM-score, GDT-TS, lDDT (C-alpha, 15 A radius).
TM-score and GDT-TS are searched over fragment-seeded superpositions, so they are lower bounds
of the true maxima. lDDT is superposition-free and blind to mirror images.

## Status

See [docs/roadmap.md](docs/roadmap.md).
