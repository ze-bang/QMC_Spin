"""lattice.translations: the cluster's translation group as site permutations. Passed to an ED code (e.g. QED_Spin)
it splits the 16-site spectrum at lam > 0 by momentum; without it the dense solve needs ~24 GiB. These tests pin that
the permutations form the translation group and are symmetries of every model term they are used with."""
import numpy as np
import pytest

import qmc_suite as q
from qmc_suite.lattice import translations


def _term_sets(model):
    return {kind: {tuple(sorted(s)): a for s, a in zip(sites, amps)} for kind, sites, amps in model.terms}


@pytest.mark.parametrize("spec", ["pyrochlore:L=1", "pyrochlore:L=2", "pyrochlore:N=32", "square:L=4",
                                  "kagome:L=3"])
def test_translations_form_the_group(spec):
    cl = q.Cluster.named(spec)
    T = [np.asarray(p) for p in translations(cl)]
    assert len(T) == cl.ncell
    assert np.array_equal(T[0], np.arange(cl.n))
    for p in T:
        assert np.array_equal(np.sort(p), np.arange(cl.n))                       # bijection
        assert np.array_equal(np.asarray(cl.sub)[p], np.asarray(cl.sub))          # keeps the sublattice
        assert np.allclose([cl.min_image(np.subtract(cl.pos[p[i]], cl.pos[i]) - np.subtract(cl.pos[p[0]], cl.pos[0]))
                            for i in range(cl.n)], 0)                                  # one rigid shift
    group = {tuple(p) for p in T}
    assert len(group) == cl.ncell
    assert all(tuple(a[b]) in group for a in T for b in T)                           # closed


@pytest.mark.parametrize("spec", ["pyrochlore:L=1", "pyrochlore:L=2"])
def test_translations_are_model_symmetries(spec):
    cl = q.Cluster.named(spec)
    m = q.pyrochlore_xxz(cl, 1.0, 0.04, 0.3, 0.02)                                    # zz, hop, hz, hx all present
    ref = _term_sets(m)
    tets = {tuple(sorted(t)) for t in cl.tets}
    for p in translations(cl):
        p = np.asarray(p)
        assert {tuple(sorted(p[list(t)])) for t in tets} == tets
        for kind, terms in ref.items():
            assert {tuple(sorted(p[list(s)])): a for s, a in terms.items()} == terms, kind
