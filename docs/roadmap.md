# Roadmap

- [x] P1 Data: PDB loader, distance map, noise / contact-only / missing-entry models
- [x] P2 Initialization: classical MDS, shortest-path completion for partial maps, chirality-aware RMSD
- [ ] P3 Optimizers
  - [x] GD (backtracking), CG (PR+ / FR), BFGS, L-BFGS, strong Wolfe line search
  - [ ] Newton, Gauss-Newton, LM
  - [ ] Benchmarks against scipy on real proteins
- [ ] P4 Physics: bond length, angle, torsion, steric repulsion terms (needed for contact-only maps)
- [ ] P5 Global: multi-start, simulated annealing, basin hopping
- [ ] P6 Evaluation: TM-score, GDT, lDDT on several proteins
- [ ] P7 Dashboard: 3D viewer for exported trajectories, convergence plots, noise sliders
- [ ] P8 Report and presentation

## Test proteins

1UBQ (ubiquitin), 1PGA (GB1), 1VII (villin headpiece)
