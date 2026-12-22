# Validation

Every engine is checked against exact results: on small systems by exact diagonalization, on larger ones by exactly
solvable limits (Bethe ansatz, free fermions, Jordan–Wigner, free spins) and by published values.

## Re-running the checks
After `pip install ".[test]"` from a clone:

    cmake -S . -B build/ctest -DQMC_PYTHON=OFF && cmake --build build/ctest -j 4 --target test_core
    ./build/ctest/test_core                        # C++ unit tests
    python -m pytest -q tests/python               # every engine against exact results; run folders; command line
    for f in examples/0*.py; do python "$f" || break; done

or, in a development build, `make test` and `make examples`. The continuous-integration workflow
(`.github/workflows/ci.yml`) runs exactly these. Seeds are fixed, so every test is deterministic.

## What the tests check
| Part | Checked against | Tests |
|---|---|---|
| RNG, lattices, loops, model, binning, jackknife | known answers (xoshiro256++ reference outputs), geometry (loop counts per site, translation group), exact sums | `tests/cpp/test_core.cpp`, `test_lattice.py`, `test_translations.py`, `test_ice.py` (exact uniformity over all 16-site ice states), `test_model_ed.py` (16-site pyrochlore ground states) |
| Directed-loop SSE (`qmc-sse`) | exact (n, M_z) histograms; dense ED of every estimator (6-site ring, 8-site square and pyrochlore clusters, incl. the spin-ice regime); Bethe ansatz; free-fermion XX rings | `test_sse_xxz.py` |
| Transverse-field Ising SSE (`qmc-tfim`) | dense ED (8-site disordered pyrochlore in a [111] field), Jordan–Wigner (random open chains), free spins, kagome-ice state counts; further-neighbour J2, J3a, J3b: bond counts and distances per site, classical energies by hand counts and enumeration, dense ED of every estimator with the extra bonds | `test_tfim.py`, `test_tfim_further.py` |
| Worm (`qmc-worm`) | dense ED with every term, inhomogeneous couplings and a gauge; Jordan–Wigner; XX rings; hexagon moves against the plain worm | `test_worm.py` |
| Replica exchange | dense ED (worm and SSE); the predicted SSE swap rate | `test_worm.py` |
| General SSE (`qmc-gsse`) and spin_model files | detailed balance and least bounce of every exit table; dense ED of every estimator on small models of every kind (spin 1/2, 1, 3/2, mixed; U(1) or not; one-site terms, free sites); the reader, the sign certificate and the refusals; deterministic and resumable run folders; loops per sweep recover after very long loops early in thermalization (12-site critical transverse-field Ising ring, T = 0.005), the `few-loops` flag; the loop-count adaptation on the recorded sequence that locked it before (`test_core`) | `test_gsse.py`, `test_spinmodel.py`, `test_core.cpp` |
| Green's-function Monte Carlo (`qmc_suite.gfmc`) | one interval of the walk against exp(-τ H^γ_FN) built explicitly (6-site chain with a signed guide and a separate importance amplitude; 16-site pyrochlore); local energies against the rows of H_FN; zero variance with the exact ground state as guide; the 16-site pyrochlore XXZ ground-state energy against dense ED; the Heisenberg chain against the Bethe ansatz; bit-identical rerun and resume; five known failure modes (tiled starts, a heavy-tailed guide, K = 0 labelled as a gradient, pair binding, a silent JAX CPU fallback) | `test_gfmc.py` |
| The `support/1` answer | the document's fields (the format's rules), every task's verdict against each engine's own check, the task table, the command line and the build's commit, on the spin_model examples and crafted models (three-site terms, frustrated signs, spin 2, diagonal only, infinite chain) | `test_support1.py` |
| Run folders, resume, provenance, command line, Python API | bit-identical reruns, resume = uninterrupted run, any thread count = one thread; refusals | `test_runs.py`, `test_cli_api.py` |

## Larger checks made during development
These were run once per engine on a cluster with several independent seeds; the code that ran them is not part of
this repository, but each can be reproduced with the programs and the exact references here.
- Directed-loop SSE: periodic XXZ rings of 32 and 64 sites at Δ = 1, 0.5, −0.5 against the Bethe ansatz; XX rings
  against free fermions; the 4 × 4 Heisenberg model against exact diagonalization; the square-lattice ground-state
  energy extrapolated to infinite size, −0.6694360(110) per site, against −0.669437(5) (Sandvik, Phys. Rev. B 56,
  11678 (1997)); the 16-site pyrochlore XXZ model at J± = 0.04 Jzz, T = 0.006–0.5 Jzz (E, C, Gs, Gc at 12
  temperatures) against exact diagonalization with QED_Spin.
- Worm: the open transverse-field Ising chain (32 sites) against Jordan–Wigner; XX rings (32, 34 sites); the 16-site
  pyrochlore at λ = 0 and λ > 0 against exact diagonalization; replica exchange on 16 and 128 sites (round trips
  checked); hexagon moves against the plain worm at 128 sites.
- Transverse-field Ising SSE: 16-site pyrochlore clusters against exact results over a wide temperature range; free spins at 432
  sites over 20 disorder realizations and 16 seeds (seed scatter / quoted error 0.95–1.03, no bias).
- General SSE (`qmc-gsse`), 16 seeds per point: the spin-1 Heisenberg chain (64 sites, T = 1/128) gives the
  ground-state energy per site −1.401482(24) against −1.401484038971(4) and the Haldane gap 0.4095(22) against
  0.41050(2) (White and Huse, Phys. Rev. B 48, 3844 (1993)); the spin-1/2 square-lattice Heisenberg antiferromagnet
  (L = 8–16, β = 2L², fit e∞ + a/L³ + b/L⁴) gives −0.669459(18) per site against −0.669437(5) (Sandvik 1997); the spin-1
  square lattice (same protocol) gives −2.328007(65) against the series value −2.3279(3) (Zheng, Oitmaa and Hamer,
  Phys. Rev. B 43, 8321 (1991)); seven sign-free examples of the spin_model library (spin-1/2 XXZ chain, spin-1/2
  Heisenberg chain in a field, transverse-field Ising chain, spin-1 chain with single-ion anisotropy, spin-3/2 XXZ
  chain, alternating spin-1/2 / spin-1 chain, 16-site pyrochlore XXZ in local frames) agree with exact diagonalization
  at three temperatures each (E, C and susceptibilities or ⟨M²⟩, pass rule below; smallest combined p 0.048, largest
  |z| 2.0); the six examples it does not claim are refused with the reason.
- GFMC (docs/gfmc.md): Heisenberg chains after the Marshall rotation against the Bethe ansatz at 16–128 sites; fixed
  node against the lowest eigenvalue of the explicitly built H^γ_FN on frustrated 16-site clusters; the 32-site
  pyrochlore XXZ model (J± = +0.05 Jzz) and the 64-site ring model against exact diagonalization.
- Pass rule: per temperature, the observables of one point are compared together by Hotelling's T² with the seeds'
  covariance (`qmc_suite.analysis.hotelling_vs_ref`; Student t for one observable), points are combined
  (`combine_p`), and a set passes at p ≥ 0.01 with no |z| > 4. A χ² of correlated observables as if independent
  false-fails several times too often (docs/sse_xxz.md, "Comparing with exact results").

## Reproducibility
A run is a deterministic function of its options, seed, stream and build: rerunning it, resuming it from a checkpoint,
or changing `threads=` gives bit-identical bins.jsonl and thermo.csv. Different builds agree to rounding: a different
compiler or CPU target (e.g. with or without fused multiply-add) changes trajectories, not statistics. Every output
records the build (`# build:` line, manifest.json).
