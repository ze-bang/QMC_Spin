"""Ice sampler: exact detailed balance on the 16-site cell (uniform over all ice states / over one sector)."""
import itertools

import numpy as np
from scipy.stats import chi2

import qmc_suite as q


def _ice_states(cl):
    tets = np.asarray(cl.tets)
    x = np.arange(1 << cl.n, dtype=np.int64)
    s = 2 * ((x[:, None] >> np.arange(cl.n)) & 1) - 1
    ok = np.all(s[:, tets].sum(2) == 0, axis=1)
    return x[ok]


def _hist(ice, rng, n_samples, thin, allow_winding):
    w = 1 << np.arange(16)
    seen = {}
    for _ in range(n_samples):
        for _ in range(thin):
            ice.loop_move(rng, allow_winding)
        k = int(((np.array(ice.spins) > 0) * w).sum())
        seen[k] = seen.get(k, 0) + 1
    return seen


def _uniform_p(seen, allowed):
    assert set(seen) <= set(allowed)
    obs = np.array([seen.get(int(a), 0) for a in allowed], float)
    exp = obs.sum() / len(allowed)
    return chi2.sf(((obs - exp) ** 2 / exp).sum(), len(allowed) - 1)


def test_uniform_over_all_ice_states():
    cl = q.Cluster.named("pyrochlore:L=1")
    states = _ice_states(cl)
    ice = q.IceSampler(cl)
    seen = _hist(ice, q.Rng(1, 0), 30000, 12, True)
    assert len(seen) == len(states)
    assert _uniform_p(seen, states) > 1e-4


def test_sector_kept_and_not_frozen():
    """With winding loops off the polarization sector is exact and the walk still moves. (An exact in-sector histogram
    test is impossible at 16 sites: contractible loops there are hexagons only, and every P = 0 state is frozen.)"""
    cl = q.Cluster.named("pyrochlore:L=2")
    ice = q.IceSampler(cl)
    r = q.Rng(2, 0)
    assert ice.sample(r, 10, [0, 0, 0])
    s0 = np.array(ice.spins)
    acc = sum(ice.loop_move(r, False) > 0 for _ in range(20000))
    assert list(ice.polarization()) == [0, 0, 0] and ice.is_ice()
    assert acc > 1000 and abs(np.dot(s0, ice.spins)) / cl.n < 0.5


def test_trap_frozen_uniform_start():
    """Known pitfall: tiled or uniform (ordered) starts can freeze at low T. The default start must decorrelate from
    the ordered state."""
    cl = q.Cluster.named("pyrochlore:L=2")
    ice = q.IceSampler(cl)
    s0 = np.array(ice.spins)
    ice.sample(q.Rng(4, 0), 20)
    assert abs(np.dot(s0, ice.spins)) / cl.n < 0.5
