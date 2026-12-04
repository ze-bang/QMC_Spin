# Changelog

## 1.1.0 (2026-12-04)
- `qmc-gsse` / `SseGeneral` (new): directed-loop SSE for any spin model in a `spin_model/1` explicit-form file whose
  terms act on one or two sites, any spin S per site (mixed allowed), U(1) or not. Per-bond sign certificate and gauge
  (rotations by pi about local z, solved over GF(2)); minimal-bounce symmetric exit tables for any linked set
  (half-shift allocation); open loops for terms with odd level changes (S^x); estimators E, C, M, M2, chiz (Kubo),
  staggered Ms2 and chis, and total-S^z sector energies. Refuses every other model with the reason (exit code 3):
  lattice form or shortcuts not expanded, infinite models, terms on three or more sites, non-Hermitian bonds, complex or
  frustrated signs (docs/sse_general.md).
- `qmc_suite.spinmodel` (new): reads spin_model files (lattice or explicit form) through the `spin_model` package;
  `explicit_document`, `certificate` (spin_model's and the engine's), `support`, `to_document` / `to_qmc_model`
  (spin-1/2 `Model` round trip), `certificate_qmc` (with the pi-flux rule of loop terms on the ice manifold),
  `lattice_document` (the six built-in lattices, same site order), `thermal_reference` (exact E, C, chiz, chis by
  dense ED), `run_gsse`; command line `python -m qmc_suite.spinmodel explicit|certificate|support|lattice`.
- `spin_model` (github.com/ze-bang/spin_model, MIT) is a new dependency, pinned to one commit: `pip install .`
  installs it. A development build without it installed reads a spin_model clone from `$SPIN_MODEL_SRC`.
- Existing engines unchanged: same output at a fixed seed, byte for byte.
- CI runs on pushes to main and on pull requests; a newer run cancels the one it supersedes.

## 1.0.0 (2026-12-04)
- Stable release: every engine's validation checks (exact and reference results, comparisons between engines) rerun
  on one build and passed.
- `qmc-sse` / `SseXxz`: lower fixed cost per sweep. The vertex list is built inside the diagonal pass and the
  same-link term of G is summed while linking, instead of a separate walk over every site's links; tighter inner
  loops. Same output at a fixed seed, byte for byte. A 432-site pyrochlore sweep in the spin-ice regime runs about
  2x faster (fixed part per sweep about 4x smaller); loop-dominated cases gain a few percent.
  `QMC_SSE_PROGRESS` lines also carry the mean seconds per sweep of each phase (`t_diag` ... `t_meas`).
  (This change is in the 1.0.0 code; the 1.0.0 CHANGELOG listed it under Unreleased.)
- `qmc-worm field=x,y,z` (pyrochlore): the field term −h Σ (n·z_i) S^z_i in the local frames and the transverse term
  −Σ Δ_i S^x_i of `qmc-tfim`, plus the hop term; `thermo.csv` gains `Mn` (= `qmc-tfim`'s M), `dMndT`, `chin` = dMn/dh
  and `Sz<g>`, from time-averaged S^z (docs/worm.md, "Field direction and random transverse fields").
- `qmc-worm` per-site transverse fields: `dist=`, `delta_file=`, `disorder_seed=`, `realization=` as in `qmc-tfim`;
  `disorder.json`.
- World-line flips in the worm (`lineflip=`, `Worm.lineflip_rate`): on by default only with the keys above; a direct
  move for sites with neither a transverse field nor a hop partner.
- Field-node moves in the worm (`fieldmove=`, `Worm.fieldmove_rate`): insert or remove two adjacent transverse-field
  nodes, or move one by heat bath, in the Z sector; on by default only with the keys above. Without them many field
  nodes (large Δ_i/T on part of the sites) relax over 10⁴+ sweeps.
- `qmc_suite.exact.projected` (dense ED with the Kubo susceptibility of any diagonal operator) and
  `exact.trace_projected` (complete-basis Lanczos trace of models with hops).
- Runs without the new keys give the same output as before, byte for byte (qmc-worm).
- `qmc-sse` / `SseXxz`: the number of directed loops per sweep is now adapted from the mean loop length over the
  thermalization (`LoopAdapt`; target 2n vertex visits per sweep on average) instead of halfway to each sweep's own
  value. The old rule followed the typical sweep, so with heavy-tailed loop lengths (spin-ice regime) the mean cost per
  sweep settled many times above the target and long thermalizations ran several times slower per sweep than short
  ones. This changes the random-number path: fixed-seed `qmc-sse` output differs from earlier builds (statistically
  the same).
- `qmc-sse` writes a checkpoint during thermalization every `ckpt_every` × `bin` sweeps, so a run stopped before
  measuring can resume; `QMC_SSE_PROGRESS=<k>` prints the loop record every k sweeps on stderr (no file changes).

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
