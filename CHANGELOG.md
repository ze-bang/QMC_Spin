# Changelog

## 0.1.0 (first public release)
Engines
- Directed-loop stochastic series expansion for U(1) spin-1/2 models (`SseXxz`, `qmc-sse`, `run_sse`): S^zS^z,
  hopping and longitudinal fields on any lattice after a sign gauge (`find_gauge`); energy, specific heat, uniform
  and staggered susceptibilities, stiffness, S^z correlations and transverse Green's functions from the directed loops
  (class-resolved and per sublattice pair; pyrochlore Gs, Gc, χ_E, χ_111); automatic vertex constant ε.
- Stochastic series expansion for transverse-field Ising models (`SseIsing`, `qmc-tfim`, `run_tfim`): random
  transverse fields (half-Lorentzian, Gaussian, box, fixed), tetrahedron plaquettes and pair clusters on the
  pyrochlore, annealing, frozen-site diagnostic, disorder averages (`qmc tfim-average`).
- Continuous-time worm (`Worm`, `qmc-worm`, `run_worm`): S^zS^z, hopping, longitudinal and transverse fields;
  pyrochlore hexagon ring-flip moves; exact heat-bath time proposals; independent temperatures, annealing or replica
  exchange.
- Replica exchange in temperature (`pt=1` in all three programs) with feedback-optimized ladders, swap rates, flow and
  round trips; `qmc_suite.sse.pt_swap_acceptance` and `pt_ladder` for SSE ladders.
- Classical sampler of the pyrochlore ice manifold (`IceSampler`, `qmc-ice`).

Shared layers
- Lattices (chain, square, triangular, honeycomb, kagome, pyrochlore; integer supercells; bonds by shell; pyrochlore
  tetrahedra, typed loops, site orders `cubic` and `primitive_scan`, translation group), models with a sign
  certificate and content hash, xoshiro256++ random-number streams.
- Run folders with full provenance (options, seeds, build), append-only bins, checksummed checkpoints and bit-identical
  resume; dirty builds refuse to run unless told to.
- Error analysis: logarithmic binning with plateau detection and τ_int, a delete-a-block jackknife over every bin,
  seed combination (`qmc combine`), Hotelling T² tests of several observables against references.
- Exact references: dense and sparse exact diagonalization, Bethe ansatz, free fermions, Jordan–Wigner, free spins,
  kagome-ice counts; export of any model to QED_Spin (`qmc_suite.qed`).

Interface
- One command-line convention for every program: `key=value` options, `--help` with every key's default and meaning,
  `config=<file.toml>` (flat TOML) for the same keys, unknown keys refused with the closest known key.
- `qmc` front end: `qmc sse|worm|tfim|ice ...`, `qmc batch` (many runs in parallel over seeds and parameters),
  `qmc analyze`, `qmc combine`, `qmc tfim-average`.
- Python: `run_sse`, `run_worm`, `run_tfim`, `run_ice` return the results with error bars and the run folder; the
  in-process engines release the GIL.
- `pip install .` builds everything and puts the programs on PATH; build options `QMC_ARCH`, `QMC_NATIVE`, `QMC_LTO`.

Known limits: see README ("Limits") and the method notes in docs/.
