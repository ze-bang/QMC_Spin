"""Square-lattice Heisenberg antiferromagnet, 4 x 4 sites: ground-state energy per site from the directed-loop SSE
(qmc-sse) at beta = 32 against exact diagonalization (Lanczos in the S^z = 0 sector, done here with scipy).

    H = J sum_<ij> S_i . S_j,  J = 1, periodic 4 x 4.
For larger L the energy per site approaches the infinite-lattice value -0.669437(5) (Sandvik, Phys. Rev. B 56, 11678
(1997)) with corrections ~ L^-3; at L = 4 it is still -0.7018. Runs in ~20 s on one core."""
import math
import tempfile

import scipy.sparse.linalg as sla

import qmc_suite as q
from qmc_suite.ed import basis, sparse_h

from _check import compare, finish

L, beta = 4, 32.0
m = q.xxz(q.Cluster.named(f"square:L={L}"), 1, 1.0, 1.0)
N = L * L
e0 = sla.eigsh(sparse_h(m, basis(N, N // 2)), k=1, which="SA", tol=1e-12)[0][0] / N
e1 = sla.eigsh(sparse_h(m, basis(N, N // 2 + 1)), k=1, which="SA", tol=1e-12)[0][0] / N
gap = N * (e1 - e0)
print(f"4 x 4 Heisenberg: exact E0/N = {e0:.10f}; the lowest triplet lies {gap:.4f} higher, so at beta = {beta:g} the "
      f"thermal shift of E/N is ~{3 * gap * math.exp(-beta * gap) / N:.0e}")
with tempfile.TemporaryDirectory() as tmp:
    r = q.run_sse(f"{tmp}/sq", model="xxz", cluster=f"square:L={L}", Jz=1.0, Jxy=1.0, T=[1.0 / beta], sweeps=32000,
                  therm=4000, bin=100, seed=3)
finish(compare([("E/N", r["E"][0][0], r["E"][1][0], e0)]))
