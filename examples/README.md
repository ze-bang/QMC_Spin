# Examples

Each example runs in under a minute on one core, prints the QMC values next to an exact reference, and exits with
status 1 if any value is more than 4 error bars away. Run them after `pip install .` (or with a development build,
see the main README):

    python examples/01_heisenberg_chain.py

| Example | Engine | Reference |
|---|---|---|
| `01_heisenberg_chain.py` | directed-loop SSE (`qmc-sse`) | Bethe ansatz, 32-site Heisenberg ring, E0/N |
| `02_xx_ring.py` | directed-loop SSE (`qmc-sse`) | free fermions, 18-site XX ring, E(T), C(T) |
| `03_square_lattice.py` | directed-loop SSE (`qmc-sse`) | exact diagonalization, 4 x 4 Heisenberg, E0/N |
| `04_ising_chain_worm.py` | worm (`qmc-worm`) | Jordan-Wigner, open transverse-field Ising chain, E, C, <S^x> |
| `05_pyrochlore_xxz.py` | directed-loop SSE (`qmc-sse`) | exact diagonalization, 8-site pyrochlore XXZ, E, C, Green's functions |
| `06_pyrochlore_tfim.py` | transverse-field Ising SSE (`qmc-tfim`) | exact diagonalization, 8-site pyrochlore in a [111] field, E, C, M |

The runs go to a temporary folder that is deleted at the end. To keep a run, call the same `qmc_suite.run_*`
function with your own `out` folder, or the program directly (`qmc-sse --help` lists its options).
