"""Heisenberg antiferromagnetic ring, 32 sites: ground-state energy per site from the directed-loop SSE (qmc-sse) at
beta = 4L against the Bethe ansatz.

    H = J sum_i S_i . S_{i+1},  J = 1, periodic.  Exact: E0/N from the Bethe equations (qmc_suite.exact.bethe_xxz_e0).
Runs in ~10 s on one core."""
import tempfile

import qmc_suite as q
from qmc_suite import exact

from _check import compare, finish

L = 32
with tempfile.TemporaryDirectory() as tmp:
    r = q.run_sse(f"{tmp}/chain", model="xxz", cluster=f"chain:L={L}", Jz=1.0, Jxy=1.0, T=[1.0 / (4 * L)],
                  sweeps=32000, therm=4000, bin=100, seed=1)
    E, dE = r["E"]
e0 = exact.bethe_xxz_e0(L, 1.0) / L
print(f"Heisenberg ring, N = {L}, beta = {4 * L}: E/N (QMC) vs Bethe ansatz E0/N = {e0:.10f}")
finish(compare([("E/N", E[0], dE[0], e0)]))
