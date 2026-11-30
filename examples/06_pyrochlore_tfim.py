"""Transverse-field Ising pyrochlore in a [111] field, 8-site cluster: energy, specific heat and magnetization from
the SSE for transverse-field Ising models (qmc-tfim) against dense exact diagonalization.

    H = Jzz sum_<ij> S^z_i S^z_j - h sum_i (n.z_i) S^z_i - Delta sum_i S^x_i,  n = [111]/sqrt 3, z_i local axes;
    Jzz = 1, h = 2, Delta = 0.6 (any energy unit).
M = (4/N) sum_i (n.z_i) S^z_i (per tetrahedron). Exact: qmc_suite.tfim.exact_thermo. Runs in ~20 s on one core."""
import tempfile

import qmc_suite as q
from qmc_suite import tfim

from _check import compare, finish

EIGHT = "pyrochlore:M=1,0,0;0,1,0;0,0,2"
Jzz, h, D, Ts = 1.0, 2.0, 0.6, [0.2, 0.4, 1.2]
cl = q.Cluster.named(EIGHT)
m = q.pyrochlore_rtfim(cl, Jzz, h, [1, 1, 1], [D] * cl.n)
ex = tfim.exact_thermo(m, Ts, q.pyrochlore_rtfim_measure(cl, [1, 1, 1]))
with tempfile.TemporaryDirectory() as tmp:
    r = q.run_tfim(f"{tmp}/tfim8", cluster=EIGHT, Jzz=Jzz, h=h, field=[1, 1, 1], dist="delta", value=D, T=Ts,
                   sweeps=32000, therm=2000, bin=20, seed=6, pt=False)
print(f"8-site transverse-field Ising pyrochlore, [111] field h = {h}, Delta = {D}: SSE vs exact diagonalization")
rows = []
for k, T in enumerate(Ts):
    rows += [(f"E/N at T = {T}", r["E"][0][k], r["E"][1][k], ex["E"][k]),
             (f"C/N at T = {T}", r["C"][0][k], r["C"][1][k], ex["C"][k]),
             (f"M   at T = {T}", r["M"][0][k], r["M"][1][k], ex["M"][k])]
finish(compare(rows))
