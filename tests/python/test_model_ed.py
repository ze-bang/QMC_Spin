"""Model layer: conventions vs exact references (16-site pyrochlore ground-state energies to 1e-10)."""
import json
import os

import numpy as np
import pytest
import scipy.sparse.linalg as sla

import qmc_suite as q
from qmc_suite.ed import basis, sparse_h

REF = json.load(open(os.path.join(os.path.dirname(__file__), "..", "data", "pyrochlore16_e0.json")))


@pytest.mark.parametrize("jpm", sorted(REF["E0"]))
def test_pyrochlore_xxz_e0_16_sites(jpm):
    m = q.pyrochlore_xxz(q.Cluster.named("pyrochlore:L=1"), 1.0, float(jpm))
    H = sparse_h(m, basis(16, 8))
    e0 = sla.eigsh(H, k=1, which="SA", tol=1e-13)[0][0]
    assert abs(e0 - REF["E0"][jpm]) < 1e-10


def test_heisenberg_ring_and_sign_certificates():
    m = q.xxz(q.Cluster.named("chain:L=4"), 1, 1.0, 1.0)
    e = np.linalg.eigvalsh(sparse_h(m, basis(4)).toarray())
    assert abs(e[0] + 2.0) < 1e-12                                    # 4-site Heisenberg ring: E0 = -2 J
    assert not m.is_sign_free()
    m.gauge = [1, -1, 1, -1]
    assert m.is_sign_free()
    assert q.pyrochlore_xxz(q.Cluster.named("pyrochlore:L=1"), 1, -0.05).sign_problems()


def test_transverse_field_leaves_fixed_sz_basis():
    m = q.pyrochlore_xxz(q.Cluster.named("pyrochlore:L=1"), 1.0, 0.04, 0.0, 0.02)
    with pytest.raises(RuntimeError):
        m.matrix_elements(basis(16, 8))
    assert m.hash() != q.pyrochlore_xxz(q.Cluster.named("pyrochlore:L=1"), 1.0, 0.04).hash()
