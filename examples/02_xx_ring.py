"""XX ring, 18 sites: energy and specific heat per site at three temperatures from the directed-loop SSE (qmc-sse)
against free fermions (Jordan-Wigner with the parity-dependent boundary condition).

    H = J sum_i (S^x_i S^x_{i+1} + S^y_i S^y_{i+1}),  J = 1, periodic.  Exact: qmc_suite.exact.xx_chain.
Runs in ~20 s on one core."""
import tempfile

import qmc_suite as q
from qmc_suite import exact

from _check import compare, finish

L, Ts = 18, [0.1, 0.3, 1.0]
with tempfile.TemporaryDirectory() as tmp:
    r = q.run_sse(f"{tmp}/xx", model="xxz", cluster=f"chain:L={L}", Jz=0.0, Jxy=1.0, T=Ts, sweeps=32000, therm=4000,
                  bin=100, seed=2)
E, C = exact.xx_chain(L, Ts, 1.0)
print(f"XX ring, N = {L}: E/N and C/N (QMC) vs free fermions")
rows = []
for k, T in enumerate(Ts):
    rows.append((f"E/N  at T = {T}", r["E"][0][k], r["E"][1][k], E[k]))
    rows.append((f"C/N  at T = {T}", r["C"][0][k], r["C"][1][k], C[k]))
finish(compare(rows))
