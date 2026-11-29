# Roadmap

- [x] P1 Data: PDB loader, distance map, noise / contact-only / missing-entry models
- [x] P2 Initialization: classical MDS, shortest-path completion for partial maps, chirality-aware RMSD
- [ ] P3 Optimizers
  - [x] GD (backtracking), CG (PR+ / FR), BFGS, L-BFGS, strong Wolfe line search
  - [x] Newton (exact Hessian, Cholesky with shift), Gauss-Newton (SVD least squares), LM (gain-ratio damping)
  - [x] Validated against scipy least_squares on a synthetic chain
  - [ ] Benchmarks on real proteins, several seeds
- [x] P4 Bounds: flat-bottom distance restraints (bond, virtual angle, excluded volume, binary contact map), handedness check
  - [ ] Check native-structure violations on real proteins and tune bounds
  - [ ] Optional: torsion potential
- [x] P5 Global: multi-start, basin hopping, simulated annealing (Metropolis, single-residue moves), `scripts/run_global.py`
  - [ ] Run on real proteins, several seeds, tune step / temperature
- [x] P6 Evaluation: TM-score, GDT-TS, lDDT, `scripts/benchmark.py`
  - [ ] Run the benchmark on the real proteins and keep `results/benchmark.md` for the report
- [ ] P7 Dashboard: 3D viewer for exported trajectories, convergence plots, noise sliders
- [ ] P8 Report and presentation

## Test proteins

1UBQ (ubiquitin), 1PGA (GB1), 1VII (villin headpiece)
