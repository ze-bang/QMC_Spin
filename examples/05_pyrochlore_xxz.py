"""Pyrochlore XXZ model on an 8-site cluster: energy, specific heat and the transverse Green's functions within and
between sublattices from the directed-loop SSE (qmc-sse) against dense exact diagonalization.

    H = Jzz sum_<ij> S^z_i S^z_j - Jpm sum_<ij> (S+_i S-_j + h.c.),  Jzz = 1, Jpm = 0.2 (sign-free for Jpm >= 0).
G_ab = (1/N) sum_{i in a, j in b} int_0^beta dtau <S+_i(tau) S-_j + S-_i(tau) S+_j>; Gs = average of G_aa over the
4 sublattices, Gc = average of G_ab over the 12 ordered pairs a != b. Exact: qmc_suite.exact.thermo (256 states).
Runs in ~30 s on one core."""
import tempfile

import numpy as np

import qmc_suite as q
from qmc_suite import exact

from _check import compare, finish

EIGHT = "pyrochlore:M=1,0,0;0,1,0;0,0,2"     # 2 primitive cells, 8 sites; every site pair is joined by two bonds
Jpm, Ts = 0.2, [0.3, 1.0]
cl = q.Cluster.named(EIGHT)
m = q.pyrochlore_xxz(cl, 1.0, Jpm)
ex = exact.thermo(m, Ts, hop_disp=q.pyrochlore_bond_displacements(cl), dim=3, groups=list(cl.sub))
Gs = np.array([np.trace(g) / 4 for g in ex["G"]])
Gc = np.array([(g.sum() - np.trace(g)) / 12 for g in ex["G"]])
with tempfile.TemporaryDirectory() as tmp:
    r = q.run_sse(f"{tmp}/pyro8", model="pyrochlore", cluster=EIGHT, Jzz=1.0, Jpm=Jpm, T=Ts, sweeps=64000, therm=4000,
                  bin=200, seed=5)
print(f"8-site pyrochlore XXZ, Jpm = {Jpm}: SSE vs exact diagonalization")
rows = []
for k, T in enumerate(Ts):
    rows += [(f"E/N at T = {T}", r["E"][0][k], r["E"][1][k], ex["E"][k]),
             (f"C/N at T = {T}", r["C"][0][k], r["C"][1][k], ex["C"][k]),
             (f"Gs  at T = {T}", r["Gs"][0][k], r["Gs"][1][k], Gs[k]),
             (f"Gc  at T = {T}", r["Gc"][0][k], r["Gc"][1][k], Gc[k])]
finish(compare(rows))
