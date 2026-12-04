"""Stage S7, the model layer: spin_model/1 files in qmc_suite (qmc_suite.spinmodel). The explicit form qmc-gsse reads
keeps the model hash; the six built-in lattices are spin_model lattice-form documents with the same site order; a
qmc_suite Model round-trips through a spin_model document; the sign certificate (spin_model's and the engine's per-bond
one) and the support table agree with the physics of every example; the thermal ED reference is checked against
exact results."""
import json
import math

import numpy as np
import pytest

import qmc_suite as q
from qmc_suite import spinmodel as smf

sm = smf.sm()

SIGN_FREE = ("xxz_chain", "xxz_chain_field", "tfim_chain", "spin1_chain_d", "spin32_chain", "mixed_spin_chain",
             "pyrochlore_xxz_local")
# example -> words the engine's refusal must contain (the terms that carry the sign or the reason they are outside it)
REFUSED = {
    "square_j1j2": ["frustrated", "cycle through sites"],
    "triangular_xxz": ["frustrated", "cycle through sites"],
    "kagome_heisenberg": ["frustrated", "cycle through sites"],
    "honeycomb_khg": ["sign problem"],
    "triangular_chirality": ["three or more sites"],
    "square_ring_exchange": ["three or more sites", "Sp_", "Sm_"],
}


def test_examples_are_all_classified():
    assert sorted(SIGN_FREE + tuple(REFUSED)) == sorted(sm.examples.names())


@pytest.mark.parametrize("name", sorted(sm.examples.names()))
def test_explicit_document_keeps_the_hash(name):
    m = sm.examples.load(name)
    doc = smf.explicit_document(m)
    assert doc["meta"]["spin_model_hash"] == m.hash
    assert sm.load(json.loads(json.dumps(doc))).hash == m.hash
    g = q.read_spin_model(json.dumps(doc))
    assert g.N == m.N and list(g.twoS) == list(m.twoS) and g.spin_model_hash == m.hash


@pytest.mark.parametrize("name", SIGN_FREE)
def test_sign_free_examples_are_claimed(name):
    c = smf.certificate(sm.examples.load(name))
    assert c["spin_model"]["sign_free"], c["spin_model"]
    assert c["qmc_gsse"]["claims"], c["qmc_gsse"]["reason"]
    assert c["sign_free"]
    s = smf.support(sm.examples.load(name))
    assert s["qmc-gsse"]["claims"]


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_refused_examples_name_the_reason(name):
    m = sm.examples.load(name)
    e = smf.engine_check(m)
    assert not e["claims"]
    for w in REFUSED[name]:
        assert w in e["reason"], (w, e["reason"])
    # the C++ reader refuses with the same reason through the program interface (GsseRefusal)
    with pytest.raises(q.GsseRefusal):
        q.GsseTables(q.read_spin_model(json.dumps(smf.explicit_document(m))))
    # spin_model's own certificate agrees except for the ring-exchange model, which is sign-free but on four sites
    c = sm.sign_certificate(m)
    assert c["sign_free"] == (name == "square_ring_exchange"), c


def test_frustrated_triangle_names_its_bonds():
    doc = {"format": "spin_model/1", "name": "triangle", "N": 3, "S": 0.5,
           "terms": [{"exchange": 1.0, "sites": [i, j]} for i, j in ((0, 1), (1, 2), (0, 2))]}
    e = smf.engine_check(doc)
    assert not e["claims"]
    assert "cycle through sites" in e["reason"] and "sites (0,1)" in e["reason"] and "sites (1,2)" in e["reason"]
    # the bipartite version (a square) is sign-free under the sublattice rotation
    sq = {"format": "spin_model/1", "N": 4, "S": 0.5,
          "terms": [{"exchange": 1.0, "sites": [i, (i + 1) % 4]} for i in range(4)]}
    e = smf.engine_check(sq)
    assert e["claims"] and e["gauge"] in ([0, 1, 0, 1], [1, 0, 1, 0]), e


def test_the_reader_refuses_what_it_does_not_read():
    with pytest.raises(q.GsseRefusal, match="lattice form"):
        q.read_spin_model(json.dumps(sm.examples.document("xxz_chain")))
    with pytest.raises(q.GsseRefusal, match="shortcut"):
        q.read_spin_model(json.dumps({"format": "spin_model/1", "N": 2, "terms": [{"exchange": 1.0, "sites": [0, 1]}]}))
    with pytest.raises(q.GsseRefusal, match="infinite"):
        q.read_spin_model(json.dumps({"format": "spin_model/1", "N": 2, "bc": "infinite", "terms": []}))
    with pytest.raises(RuntimeError, match="unknown key"):
        q.read_spin_model(json.dumps({"format": "spin_model/1", "N": 2, "termz": []}))
    # a term that is not Hermitian on its own sites
    doc = {"format": "spin_model/1", "N": 2, "terms": [{"c": 1.0, "ops": [["Sp", 0], ["Sm", 1]]}]}
    with pytest.raises(q.GsseRefusal, match="not Hermitian"):
        q.GsseTables(q.read_spin_model(json.dumps(doc)))
    # complex hopping on an open chain: no pi rotation makes it real
    doc = {"format": "spin_model/1", "N": 2, "terms": [{"c": [0.0, 0.5], "ops": [["Sp", 0], ["Sm", 1]], "hc": True}]}
    with pytest.raises(q.GsseRefusal, match="complex element"):
        q.GsseTables(q.read_spin_model(json.dumps(doc)))
    # S^x S^z: the sign of the flip depends on the other spin
    doc = {"format": "spin_model/1", "N": 2, "terms": [{"c": 1.0, "ops": [["Sx", 0], ["Sz", 1]]}]}
    with pytest.raises(q.GsseRefusal, match="both signs"):
        q.GsseTables(q.read_spin_model(json.dumps(doc)))


LATTICES = ("chain:L=8", "square:L=4", "triangular:L=4", "honeycomb:L=3", "kagome:L=3", "pyrochlore:L=1",
            "pyrochlore:N=32", "square:M=2,2,0;2,-2,0;0,0,1")


@pytest.mark.parametrize("spec", LATTICES)
def test_builtin_lattices_have_the_same_site_order(spec):
    cl = q.Cluster.named(spec)
    m = sm.load(smf.lattice_document(spec))
    assert m.N == cl.n
    assert smf.site_permutation(cl, m) == list(range(cl.n))
    # the shell-1 bonds are the same pairs (each image once)
    ij, _ = cl.bonds(1)
    ours = sorted(tuple(sorted(p)) for p in ij)
    theirs = sorted(tuple(sorted(s for _, s in ops)) for c, ops in m.canonical()[0] if [o for o, _ in ops] == ["Sz", "Sz"])
    assert ours == theirs


def _ground(model):
    import scipy.sparse.linalg as sla
    from qmc_suite import ed
    st = ed.basis(model.n)
    return float(sla.eigsh(ed.sparse_h(model, st), k=1, which="SA")[0][0])


def test_xxz_models_round_trip():
    for model in (q.pyrochlore_xxz(q.Cluster.named("pyrochlore:L=1"), 1.0, 0.07, 0.1, 0.05),
                  q.xxz(q.Cluster.named("chain:L=10"), 1, 1.0, 0.7, 0.2)):
        doc = smf.to_document(model)
        back = smf.to_qmc_model(doc)
        assert sm.load(smf.to_document(back)).hash == sm.load(doc).hash
        # the same Hamiltonian: spin_model's reference ED and qmc_suite's ED agree on the ground energy
        e_sm = sm.ed.ground_energy(sm.load(doc))["E0"]
        assert abs(e_sm - _ground(model)) < 1e-8 * max(1.0, abs(e_sm))
    # loops round-trip too
    m = q.Model(6)
    m.add("loop", [[0, 1, 2, 3, 4, 5]], [0.3])
    m.add("zz", [[0, 1]], [1.0])
    back = smf.to_qmc_model(smf.to_document(m))
    assert sm.load(smf.to_document(back)).hash == sm.load(smf.to_document(m)).hash


def test_to_qmc_model_refuses_with_the_reason():
    with pytest.raises(ValueError, match="spin-1/2 only"):
        smf.to_qmc_model(sm.examples.load("spin1_chain_d"))
    with pytest.raises(ValueError, match="no qmc_suite term kind"):
        smf.to_qmc_model(sm.examples.load("honeycomb_khg"))


def test_ice_manifold_certificate_gives_the_pi_flux_rule():
    geo = pytest.importorskip("qmc_suite.gfmc.geometry")   # hexagons and the pi-flux rule of the GFMC module
    cl = q.Cluster.named("pyrochlore:L=1")
    hexes = [list(h) for h in geo.hexagons(cl)]
    try:
        geo.sign_rule_f(cl)
        has_rule = True
    except ValueError:
        has_rule = False
    for K in (0.1, -0.1):
        m = q.Model(cl.n)
        m.add("loop", hexes, [K] * len(hexes))
        c = smf.certificate_qmc(m, hilbert="ice")
        if K > 0:
            assert c["sign_free"] and c["gauge_kind"] == "identity"
            continue
        # K < 0: sign-free exactly when qmc_suite's pi-flux rule exists on this cluster, and then it is that rule
        assert c["sign_free"] == has_rule
        if has_rule:
            assert c["gauge_kind"] == "pi-flux rule (ice manifold)"
            rot = set(c["certificate"]["gauge"])
            assert all(len(rot & set(h)) % 2 == 1 for h in hexes)


def test_transverse_hop_leaves_the_ice_manifold():
    # refused on the ice manifold, sign-free in the full space (J+- > 0)
    cl = q.Cluster.named("pyrochlore:L=1")
    m = q.pyrochlore_xxz(cl, 1.0, 0.05)
    assert not smf.certificate_qmc(m, hilbert="ice")["sign_free"]
    assert smf.certificate_qmc(m, hilbert="full")["sign_free"]


def test_thermal_reference_against_exact_results():
    # two spins 1/2, H = J S1.S2: singlet -3J/4, triplet J/4
    doc = {"format": "spin_model/1", "N": 2, "S": 0.5, "terms": [{"exchange": 1.0, "sites": [0, 1]}]}
    T = np.array([0.3, 1.0])
    r = smf.thermal_reference(doc, T, pattern=[1, -1])
    b = 1 / T
    Z = np.exp(3 * b / 4) + 3 * np.exp(-b / 4)
    E = (-0.75 * np.exp(3 * b / 4) + 0.75 * np.exp(-b / 4)) / Z
    assert np.allclose(r["E"], E / 2, atol=1e-12)
    chi = b * (2 * np.exp(-b / 4)) / Z / 2                       # beta <M^2>/N, M = +-1 in two triplet states
    assert np.allclose(r["chiz"], chi, atol=1e-12)
    # free spin S = 1 in a field h along x (not U(1)): chi_zz = (1/N) * Kubo of S^z
    doc = {"format": "spin_model/1", "N": 1, "S": 1, "terms": [{"field": [-0.4, 0, 0], "sites": [0]}]}
    r = smf.thermal_reference(doc, [0.5])
    # eigenvalues -0.4 m (m = -1, 0, 1) along x; <S^z> = 0; chi_zz = sum over the transverse response
    b, h = 2.0, 0.4
    Z = 1 + 2 * math.cosh(b * h)
    # S^z connects m_x = 0 with m_x = +-1 (|<|S^z|>|^2 = 1/2 each): chi = sum |A|^2 (p_n - p_m)/(E_m - E_n)
    p = {m: math.exp(b * h * m) / Z for m in (-1, 0, 1)}
    chi = 0.0
    for m in (-1, 1):
        chi += 2 * 0.5 * (p[0] - p[m]) / (-h * m - 0.0)
    assert abs(r["chiz"][0] - chi) < 1e-12
