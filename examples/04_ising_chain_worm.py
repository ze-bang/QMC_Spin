"""Transverse-field Ising chain, 8 sites with open ends: energy, specific heat and transverse magnetization per site
from the continuous-time worm (qmc-worm, transverse-field nodes) against Jordan-Wigner free fermions.

    H = J sum_i S^z_i S^z_{i+1} - Delta sum_i S^x_i,  J = 1, Delta = 0.8, open chain.
In qmc-worm the transverse field is -lam sum (S+ + S-) = -2 lam sum S^x, so lam = Delta / 2; <X> = <S+ + S->/site.
Exact: qmc_suite.tfim.jw_open_chain, jw_open_chain_x. Runs in ~15 s on one core."""
import tempfile

import qmc_suite as q
from qmc_suite import tfim

from _check import compare, finish

n, D, Ts = 8, 0.8, [0.3, 0.6]
with tempfile.TemporaryDirectory() as tmp:
    r = q.run_worm(f"{tmp}/chain", model="xxz", cluster=f"chain:L={n}", bc="open", Jz=1.0, Jxy=0.0, lam=D / 2, T=Ts,
                   steps=400, therm=500, sweeps=20000, bin=100, seed=4)
E, C = tfim.jw_open_chain(1.0, [D] * n, Ts)
X = tfim.jw_open_chain_x(1.0, [D] * n, Ts)
print(f"open transverse-field Ising chain, N = {n}, Delta = {D}: worm vs Jordan-Wigner")
rows = []
for k, T in enumerate(Ts):
    rows += [(f"E/N  at T = {T}", r["E"][0][k], r["E"][1][k], E[k]),
             (f"C/N  at T = {T}", r["C"][0][k], r["C"][1][k], C[k]),
             (f"<X> at T = {T}", r["X"][0][k], r["X"][1][k], X[k])]
finish(compare(rows))
