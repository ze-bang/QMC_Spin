# QMC_Spin

Quantum Monte Carlo for quantum spin lattice models: a C++20 library with command-line programs and a Python package
(`qmc_suite`). It samples finite-temperature equilibrium of sign-free spin models on chains, square, triangular,
honeycomb, kagome and pyrochlore lattices, and of any sign-free model with terms on one or two sites and any spin S
read from a `spin_model` file, and projects out ground states with Green's-function Monte Carlo (exact on sign-free
models, a fixed-node upper bound otherwise). Its five engines share one lattice and model layer, one random-number and
provenance layer, and one error analysis:

| Engine | Program / Python | Models | Main observables | Checked against |
|---|---|---|---|---|
| Directed-loop stochastic series expansion (SSE) | `qmc-sse`, `run_sse`, `SseXxz` | U(1) XXZ: S^zS^z, hopping (S⁺S⁻ + h.c.), longitudinal field, on any lattice after a sign gauge | E, C, uniform and staggered susceptibilities, stiffness, S^z correlations, transverse Green's functions | Bethe ansatz, free fermions, exact diagonalization, the square-lattice ground-state energy (Sandvik 1997) |
| SSE for transverse-field Ising models | `qmc-tfim`, `run_tfim`, `SseIsing` | S^zS^z, longitudinal and (random) transverse fields; any signs; pyrochlore further-neighbour J2, J3a, J3b | E, C, M, dM/dT, bond energies, ⟨S^z⟩, ⟨S^x⟩ per sublattice | Jordan–Wigner, free spins, exact diagonalization, ice-state counts |
| Continuous-time worm | `qmc-worm`, `run_worm`, `Worm` | XXZ plus a uniform or per-site random transverse field (single-spin flips); pyrochlore hexagon ring-flip moves; pyrochlore field along any direction in local frames (`field=`) | E, C, ⟨S^x⟩, Green's functions per sublattice pair; with `field=`: projected M, dM/dT, χ, ⟨S^z⟩ per sublattice | Jordan–Wigner, free fermions, exact diagonalization, `qmc-tfim` |
| General directed-loop SSE | `qmc-gsse`, `SseGeneral`, `qmc_suite.spinmodel` (`run_gsse`) | any `spin_model/1` file whose terms act on one or two sites, any spin S per site (mixed allowed), U(1) or not, sign-free after a rotation by π about the local z axis of some sites; every other model is refused with the reason | E, C, M, uniform and staggered susceptibilities, energies of total-S^z sectors (gaps) | exact diagonalization (seven sign-free spin_model examples with spin 1/2, 1, 3/2 and mixed spins), the spin-1 chain ground-state energy and Haldane gap (White and Huse 1993), the spin-1/2 (Sandvik 1997) and spin-1 (series expansion, Zheng, Oitmaa and Hamer 1991) square-lattice ground-state energies |
| Green's-function Monte Carlo (GFMC) with fixed node | `qmc gfmc run\|plan\|bracket`, `qmc_suite.gfmc` (Python/JAX) | ground states of spin-1/2 models with S^zS^z, longitudinal and transverse fields, hopping and ice-manifold loop flips (pyrochlore XXZ, ring and bulk loop models with couplings given as numbers, the Heisenberg chain, any `Model` with these terms); exact when sign-free in the gauged basis, a fixed-node upper bound with a signed guide | E0 over projection windows E(L); forward-walking ground-state averages: C_ij, S(q), monopole density, flippable hexagons | Bethe ansatz, exact diagonalization, the lowest eigenvalue of the explicitly built fixed-node Hamiltonian |
| Replica exchange in temperature | `pt=1` in `qmc-sse`, `qmc-worm`, `qmc-tfim` | — | swap rates, round trips, flow | exact diagonalization (worm, SSE); predicted SSE swap rates |
| Pyrochlore ice sampler (classical) | `qmc-ice`, `IceSampler` | 2-in-2-out states, all or one polarization sector | loop statistics | exact uniformity over all 16-site ice states |

Exact references come with the package: dense and sparse exact diagonalization (`qmc_suite.exact`, `qmc_suite.ed`,
`qmc_suite.tfim`), the Bethe ansatz, free fermions and Jordan–Wigner, and an exporter of any model to
[QED_Spin](https://github.com/ze-bang/QED_Spin) for larger exact diagonalization (`qmc_suite.qed`, optional).

## Install
Needs a C++20 compiler (tested with GCC 12 and 13), CMake ≥ 3.20 and Python ≥ 3.10. From a clone:

    pip install .              # or: pip install ".[test]" to run the tests

This builds the engines, installs the Python package `qmc_suite` and puts the programs `qmc-sse`, `qmc-worm`,
`qmc-tfim`, `qmc-gsse`, `qmc-ice` and the front end `qmc` on your PATH (inside the active environment). It also
installs [spin_model](https://github.com/ze-bang/spin_model) (MIT), the model-file package that `qmc_suite.spinmodel`
reads, at a pinned commit (fetched from GitHub), and [JAX](https://github.com/jax-ml/jax), which the GFMC engine
runs on (JAX's CPU build; for a GPU, install JAX's GPU build as its documentation says). Nothing needs to be sourced.
Tested on Linux; macOS builds in continuous integration (without OpenMP the `threads=` option runs serially).

Build options (pass with `pip install . -C cmake.define.QMC_NATIVE=ON`, or `-D...` to CMake):
`QMC_ARCH=auto` (default: `-march=x86-64-v3` on x86-64 CPUs that have AVX2/FMA, the compiler default elsewhere),
`QMC_ARCH=none` (portable binaries), `QMC_NATIVE=ON` (`-march=native`), `QMC_LTO=ON` (link-time optimization).
Results are bit-for-bit reproducible for a given build; see docs/validation.md.

Development build (C++ tests and programs in `build/dev`, Python from the source tree): `make build`, `make test`,
`make examples`. It needs numpy, scipy, threadpoolctl, jax, pytest and spin_model installed, or `SPIN_MODEL_SRC` set
to a spin_model clone.

## Quick start
Command line: every option is `key=value`; `--help` lists them with defaults and meanings, a `config=<file.toml>`
file can hold the same keys, and an unknown key is refused with the closest known one.

    qmc-sse --help
    qmc-sse model=xxz cluster=chain:L=32 Jz=1 Jxy=1 T=0.0078125 sweeps=32000 therm=4000 seed=1 out=runs/heis32
    qmc analyze runs/heis32

Each run writes a new folder (`manifest.json` with every option, the build and the seeds; `bins.jsonl`;
`summary.csv`; `thermo.csv` with one row per temperature, mean and error of every observable; a checkpoint). A folder
is never overwritten; `resume=1` continues a stopped run, bit-identical to an uninterrupted one.

Python:

    import qmc_suite as q
    r = q.run_sse("runs/heis32", model="xxz", cluster="chain:L=32", Jz=1, Jxy=1, T=[1 / 128], sweeps=32000, therm=4000)
    E, dE = r["E"]                       # arrays over r.T
    print(r.table("E", "C"))
    from qmc_suite import exact
    print(exact.bethe_xxz_e0(32, 1.0) / 32)

`run_worm` and `run_tfim` work the same way. The engines and the lattice and model objects are also available in
process (`q.Cluster`, `q.Model`, `q.SseXxz`, `q.Worm`, `q.SseIsing`, and the drivers `qmc_suite.sse.simulate`,
`qmc_suite.worm.simulate`, `qmc_suite.tfim.simulate`).

Many runs at once (seeds, temperatures, sizes) on all cores: `qmc batch` (docs/parallel.md):

    qmc batch -j 16 --vary seed=1..64 sse model=xxz cluster=square:L=16 T=0.0625 sweeps=50000 out=runs/sq16_s{seed}
    qmc combine runs/sq16_s*

The `examples/` folder has six scripts, each under a minute on one core, that compare a run with an exact result.

**Any spin model from a model file** (`spin_model/1`, the format of the `spin_model` package): `qmc-gsse` runs every
model whose terms act on one or two sites, with any spin S per site, once a rotation by pi about the local z axis of
some sites removes the sign problem; anything else is refused with the reason (docs/sse_general.md):

    python -m qmc_suite.spinmodel certificate model.json             # sign-free? under which gauge?
    python -m qmc_suite.spinmodel explicit model.json > model.x.json # the explicit form qmc-gsse reads
    qmc-gsse model=model.x.json T=0.5,1 sweeps=100000 therm=10000 seed=1 out=runs/x

## Asking before running
Before starting a run, ask which tasks QMC_Spin can do on a model file, with which engine, and why not where it
cannot. Nothing is simulated:

    python -m qmc_suite.spinmodel support1 model.json    # JSON: per task can, engine, reasons, approximation
    python -m qmc_suite.spinmodel support model.json     # per engine: which one claims the model, why the others refuse

In Python: `qmc_suite.spinmodel.support_answer(model)`. The answer covers six tasks (ground state, spectrum,
thermodynamics, dynamics, quench, classical order) in the `support/1` format shared by spin-model codes, which the
Spin_Suite planner reads; it names the version and commit of this installation (`qmc_suite.commit()`).
docs/sse_general.md lists what each answer means.

## Limits
- **Sign problem.** Only models that are sign-free after a gauge are accepted: ferromagnetic hopping or
  antiferromagnetic hopping on bipartite lattices (the SSE and the worm); any transverse-field Ising model; with
  `qmc-gsse`, any one- or two-site terms of any spin S that a rotation by pi about local z on some sites makes
  sign-free. Frustrated antiferromagnetic hopping (triangular, kagome, pyrochlore with J± < 0), complex couplings and
  terms on three or more sites are refused with the offending terms. GFMC runs such a model as fixed node, whose energy
  is an upper bound on the ground-state energy (flag `fixed-node`; a signed guide sets the nodes; docs/gfmc.md).
- The SSE for XXZ models takes no transverse field (use the worm), and the transverse-field Ising SSE no hopping.
- Pyrochlore spin-ice regime (J± ≲ 0.05 Jzz, T ≪ Jzz): slow relaxation, heavy-tailed Green's-function samples and a
  noisy SSE specific heat; use long thermalization, the scatter over many seeds, and the worm for C (docs/sse_xxz.md).
- Replica exchange: SSE ladders need ~√⟨n⟩ more temperatures than worm ladders (`qmc_suite.sse.pt_ladder` builds
  them); worm replica exchange has been checked up to 128 sites (docs/worm.md).
- Transverse-field Ising SSE: sites with a transverse field far below T can freeze at low T (flagged; docs/sse_ising.md).
- GFMC: too few walkers for the projection window leave E(L) above E0 (flagged `population-bias`), and a guide with
  heavy-tailed weights biases the energy upward at any walker number (flagged `heavy-tail`); runs are bit-identical on
  the CPU only (docs/gfmc.md).
- Run times of the XXZ SSE can differ between seeds (its loop count per sweep is set during thermalization; with
  0.1.0, in one benchmark, 2 of 192 seeds took 2.4 and 3.5 times as long as the median; the count now comes from the
  mean loop length over the thermalization), so give `qmc batch` several runs per core (docs/parallel.md).

## Documentation
- `docs/conventions.md`: spins, terms, lattices, observables (every engine uses these).
- `docs/sse_xxz.md`, `docs/sse_ising.md`, `docs/worm.md`: methods, estimators, settings and known limits.
- `docs/sse_general.md`: `qmc-gsse` and spin_model files (any S, any one- or two-site terms; refusals; the
  `support/1` answer).
- `docs/gfmc.md`: Green's-function Monte Carlo: guides, fixed node, forward walking, run folders, error analysis,
  limits.
- `docs/parallel.md`: threads, `qmc batch`, clusters, Python threads.
- `docs/validation.md`: what is checked against what, and how to re-run it.
- `benchmarks/`: timing of every engine (`bench.py`, `RESULTS.md`).

## Citing
If you use QMC_Spin in published work, please cite it (`CITATION.cff`): Zhengbang Zhou, QMC_Spin,
https://github.com/ze-bang/QMC_Spin.

## License
MIT (`LICENSE`).
