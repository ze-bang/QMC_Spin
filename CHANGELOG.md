# Changelog

## Unreleased
- **`qmc gfmc` no longer fills in a model, size or coupling that was left out.** `model=chain` without `L_chain=`
  ran a 32-site chain, the other models without `cluster=` ran the 64-site pyrochlore cluster, and a command without
  `model=` ran the pyrochlore XXZ model; each is now refused with a message that names the key. So are a missing
  `Jpm=` (`model=pyrochlore_xxz`, `bracket`, and `guide=monopole` without `a=`, whose default a comes from J±), a
  missing bulk coupling, `x=` without `f=`, `importance=` without `node=`, and `bracket` without `guide_minus=` or
  `out=`; these stopped with a Python traceback before, and `guide=monopole` on the ring, bulk or chain models without
  `a=` or `Jpm=` used a = 0.5. The defaults that remain are written in the help and in `docs/gfmc.md`: `Jzz=1 h=0`,
  `K=1 classes=hex`, `Jz=1 Jxy=1 marshall=1`, `guide=uniform`, `importance=uniform`, `guide_plus=monopole`.
  Commands that give these keys build the same problem as before, and their fixed-seed output is unchanged.
- `gfmc.pyrochlore_xxz(cluster, Jzz=1.0, *, Jpm, h=0.0)`: J± has no default (it was 0.05) and is given by keyword,
  as is `h`.

## 2.0.0 (2026-12-20)
- First release with the GFMC engine (below). A major version: three public names are removed (below, each with
  its replacement). New dependency: jax, which the GFMC engine runs on.
- **Fix: functions that fork worker processes (a `workers=` or `procs=` argument, e.g. `qmc_suite.exact.trace_projected`)
  could hang** once the calling process had run a multithreaded BLAS call: a forked worker keeps the BLAS thread
  pool's bookkeeping but not its threads, and an OpenMP-threaded BLAS then waits for them forever. While the workers
  live, BLAS and OpenMP now run one thread in the caller and in every worker (`threadpoolctl`, a new dependency). Runs
  that already limited BLAS to one thread are unchanged, byte for byte.
- `make test` runs every Python test file in its own process (`tests/run_python_tests.sh`), one BLAS and OpenMP thread
  each.
- **Removed public names** (nothing in this package called them). Looking one up now raises an ImportError that
  names its replacement:
  - `qmc_suite.run_ice` (and `qmc_suite.api.run_ice`): use `run_program("qmc-ice", out, cluster=..., sweeps=...,
    therm=..., seed=...)`; the program `qmc-ice` is unchanged.
  - `qmc_suite.min_image_displacements` (compiled binding): use `bond_displacements(cluster, shell)` for
    `xxz(cluster, shell, ...)`, `pyrochlore_bond_displacements(cluster)` for `pyrochlore_xxz`, or
    `Cluster.min_image(x_j - x_i)` for each hop of another model.
  - `qmc_suite.spinmodel.site_permutation`: `lattice_document(spec)` numbers the sites as `Cluster.named(spec)` does,
    and `qmc-gsse` runs in the spin_model file's own site order; to match other positions, compare
    `Cluster.min_image(p - x)` over `model.geometry["positions"]` and `Cluster.pos`.
- **New in the package: the GFMC engine `qmc_suite.gfmc`** and its command `qmc gfmc run|plan|bracket`
  (`docs/gfmc.md`): continuous-time Green's-function Monte Carlo, exact on sign-free models and fixed node otherwise,
  with forward walking, separate node and importance guides, and checkpoint/restart. The bulk model
  (`gfmc.bulk_model`, `qmc gfmc model=bulk`) takes its couplings as numbers in Jzz units (`Khex= c7= nu_mean= a8= b8=
  Kchain= Ksite= V=`); its series couplings are not part of this release, and `model=bulk x= f=` stops with a message
  that says so. `sign_order=primitive_scan` (`SignRule(..., order="primitive_scan")`, also for `MonopolePenalty`)
  takes the U sign rule's free variables in the order `Cluster.site_order("primitive_scan")`; the sign guide's label
  then ends in `:primitive_scan`. Any other order name is refused.

## 1.2.0 (2026-12-10)
- First release that Spin_Suite 1.0 can plan with: its planner reads the `support/1` answer below directly from
  this package.
- **Fix: `qmc-gsse` / `SseGeneral` could freeze its number of loops per sweep.** The number is adapted during
  thermalization. One very long loop while the string was still filling, or a loop undone by the hang guard, could
  set 1-8 loops per sweep for the rest of thermalization, and the run then measured a configuration that hardly
  moved: on the 12-site transverse-field Ising ring at the critical field, T = 0.005, 3 of 16 seeds were 0.001-0.01
  per site too high in energy, and the spread between seeds hid it. Now a loop undone by the hang guard is left out
  of the adaptation (it changed nothing and its length is unknown), and loops longer than 2n lower the count at most
  4 times below what they would give counted at 2n visits each (C++ member `SseGeneral::long_ratio`, default 4).
  Runs where neither happens give the same output at a fixed seed as 1.1.0, byte for byte; the others take a new
  random path. Checkpoints keep a fourth number in `adapt_state`; older ones resume.
- **Public 1.1.0 has this fault, in `qmc-gsse` only** (1.1.0 is the first release with `qmc-gsse`; no other engine is
  affected). To check a saved 1.1.0 `qmc-gsse` run: for each row of `loops.csv` (one per temperature), coverage =
  nloops x mean_loop_length / (2 n_mean), one sweep's loop visits over the 2 n_mean the adaptation aims at. Healthy
  runs give 0.5 or more; frozen ones gave 0.006-0.03. Look also for the flag `no-plateau:E` in `thermo.csv` (the
  energy's error at the two longest bin lengths differs by over 10 %). Rerun with 1.2.0 any run below 0.5.
- `qmc-gsse` thermo.csv: new flag `few-loops` when the measuring sweeps ask for over 4 times the loops per sweep that
  thermalization fixed (the run covers under a quarter of the string per sweep and may not be equilibrated).
- `qmc-gsse` / `SseGeneral`: memory of a loop that the hang guard undoes. The undo record held one 16-byte entry per
  vertex visit, up to loop_cap (4n + 100) entries (~3.5 GB for one runaway loop at n ~ 5900 operators, kept for the
  rest of the run); it now holds at most n + 64 entries (each vertex's state before the loop, once), whatever the
  loop's length. Same output at a fixed seed, byte for byte. `SseGeneral.undo_capacity` (new, read-only) reports it.
- `qmc_suite.spinmodel.support_answer(model)` and `python -m qmc_suite.spinmodel support1 FILE` (new): the
  `support/1` answer, per task (ground_state, spectrum, thermodynamics, dynamics, quench, classical_order) can or
  cannot, the engine, the reasons and what an approximate answer gives up; a model refused as a whole (infinite bc)
  is "cannot" for every task (docs/sse_general.md). `qmc_suite.commit()` (new): the commit the installation was
  built from. `support()` and every other output unchanged.
- `qmc-tfim`: further-neighbour Ising couplings on the pyrochlore, options `J2` (second neighbours, √3 r_nn, 12 per
  site), `J3a` (third neighbours along a bond chain, site at the midpoint, 6 per site) and `J3b` (third neighbours
  across a hexagon, 6 per site), all S^z S^z along the local axes, default 0. Each nonzero coupling adds its bond class
  to thermo.csv (`EJ2`, `EJ3a`, `EJ3b`, per tetrahedron). Python: `pyrochlore_further_bonds(cluster, kind)` and
  keyword arguments `J2`, `J3a`, `J3b` of `pyrochlore_rtfim` and `pyrochlore_rtfim_measure` (docs/sse_ising.md).
  With the couplings 0 (or left out) the output is the same as before, byte for byte, and older run folders resume.
- Every other engine and option (`qmc-sse`, `qmc-worm`, replica exchange, `qmc-tfim` without the new couplings):
  same output at a fixed seed as 1.1.0, byte for byte.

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
