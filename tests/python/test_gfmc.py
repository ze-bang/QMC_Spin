"""Tests of the GFMC engine: exact one-interval propagators (the walk's rates, weights and
fixed-node terms against exp(-tau H^gamma_FN)), local-energy identities against the explicitly built H_FN, a
zero-variance check with the exact ground state as guide, bit-identical rerun and resume, and one regression test per
known GFMC failure mode."""
import json
import os

import jax
import numpy as np
import pytest

import qmc_suite as q
from qmc_suite import gfmc
from qmc_suite.gfmc import exact as ex
from qmc_suite.gfmc import geometry as geo
from qmc_suite.gfmc.engine import Engine

SMALL = dict(allow_dirty=1, quiet=1)
# Bulk-model couplings for the tests (Jzz units). Khex = 12 x^3 at x = J±/Jzz = -0.1 is the leading order (Hermele,
# Fisher and Balents 2004); the others are illustrative values that switch on every term of bulk_model (the hexagon's
# environment slope c7, the eight-site N_par term, chain, site-sharing, RK V), not the couplings of a physical point.
BULK_DEMO = dict(Khex=-0.012, c7=-2e-4, nu_mean=2.0, a8=1e-3, b8=5e-4, Kchain=2e-3, Ksite=5e-4, V=1e-3)


@pytest.fixture(scope="module")
def pyro16():
    cl = q.Cluster.named("pyrochlore:L=1")
    return cl, ex.sz_basis(16, 8)


def one_interval(p, guide, X0, tau, gamma, seed, ET=0.0):
    """Run one GFMC interval (no reconfiguration) for walkers X0; return final configs and weights."""
    eng = Engine(p, guide, len(X0), tau, gamma=gamma, kmax_margin=10.0, kv_margin=10.0)
    eng.size(X0)
    eng.compile(X0, ET=ET)
    r = eng.interval(eng.to_device(X0), jax.random.PRNGKey(seed))
    return np.asarray(r["Xe"])[:, :p.n].astype(np.int8), np.exp(np.asarray(r["logw"]))


# ------------------------------------------------------------------------------------- exact dynamics
@pytest.mark.parametrize("gamma", [0.0, 0.7])
def test_one_interval_equals_exact_propagator_chain(gamma):
    """6-site chain, signed random guide (TabulatedGuide, many violating pairs) with a separate importance amplitude:
    E[w delta(X(tau) = y)] over walkers started at x must equal |psi_I(y)| <y|exp(-tau H^gamma_FN)|x> s(y)s(x)/|psi_I(x)|
    for every y (the 20 S^z = 0 states)."""
    cl, p = gfmc.chain_heisenberg(6, Jz=0.7, Jxy=1.0, marshall=False)
    st = ex.sz_basis(6, 3)
    rng = np.random.default_rng(11)
    node = gfmc.TabulatedGuide(st, rng.choice([-1.0, 1.0], len(st)) * rng.uniform(0.5, 1.5, len(st)), "node")
    imp = gfmc.TabulatedGuide(st, rng.uniform(0.5, 2.0, len(st)), "imp")
    g = gfmc.Product(node=node, importance=imp)
    H = ex.problem_matrix(p, st)
    psiN = node.amps[np.searchsorted(node.states, st)]
    psiI = imp.amps[np.searchsorted(imp.states, st)]
    tau = 0.6
    Gt, keep = ex.importance_propagator(H, psiI, psiN, gamma, tau)
    x0 = 5
    M = 200000
    X0 = np.repeat(ex.spins(st[[x0]], 6), M, 0)
    X, w = one_interval(p, g, X0, tau, gamma, seed=3)
    idx = np.searchsorted(st, ex.bits(X))
    est = np.bincount(idx, weights=w, minlength=len(st)) / M
    est2 = np.bincount(idx, weights=w * w, minlength=len(st)) / M
    err = np.sqrt(np.maximum(est2 - est ** 2, 1e-300) / M)
    z = (est - Gt[:, x0]) / err
    assert np.abs(z).max() < 4.5, (z, est, Gt[:, x0])
    assert np.mean(z ** 2) < 2.0


def test_one_interval_equals_exact_propagator_pyrochlore(pyro16):
    """16-site pyrochlore XXZ at J± = -0.1 with the dressed monopole guide at gamma = 0.5 (feature tables, sign
    features, violating moves): weighted means of the weight, the monopole count and S^z_0 S^z_1 after one interval
    from a monopole state equal the exact propagator's."""
    cl, st = pyro16
    p = gfmc.pyrochlore_xxz(cl, Jpm=-0.1)
    g = gfmc.MonopolePenalty(0.4, sign="Udress")
    H = ex.problem_matrix(p, st)
    psi = ex.guide_vector(g, cl, st)
    import scipy.sparse.linalg as spla
    Hg, keep, _ = ex.fixed_node_matrix(H, psi, 0.5)
    assert len(keep) == len(st)
    X = ex.spins(st, 16)
    T = np.asarray(cl.tets)
    mono = (np.abs(X[:, T].sum(-1)) > 0).sum(1).astype(float)
    i0 = int(np.flatnonzero(mono == 2)[7])
    tau = 0.8
    e0 = np.zeros(len(st))
    e0[i0] = 1.0
    u = spla.expm_multiply(-tau * Hg, e0)
    Gcol = np.abs(psi) * np.sign(psi) * u * np.sign(psi[i0]) / np.abs(psi[i0])
    M = 100000
    Xw, w = one_interval(p, g, np.repeat(X[[i0]], M, 0), tau, 0.5, seed=5)
    idx = np.searchsorted(st, ex.bits(Xw))
    for obs in (np.ones(len(st)), mono, X[:, 0] * X[:, 1] / 4.0):
        exact = Gcol @ obs
        vals = w * obs[idx]
        z = (vals.mean() - exact) / (vals.std() / np.sqrt(M))
        assert abs(z) < 4.5, (z, vals.mean(), exact)


def test_local_energy_equals_exact_fixed_node_rows(pyro16):
    """Engine E_L(x) = (H^gamma_FN psi_I)(x)/psi_I(x) exactly, for a product guide on the 16-site pyrochlore."""
    cl, st = pyro16
    p = gfmc.pyrochlore_xxz(cl, Jpm=-0.07, h=0.1)
    g = gfmc.Product(node=gfmc.MonopolePenalty(0.3, sign="U"), importance=gfmc.MonopolePenalty(0.6))
    H = ex.problem_matrix(p, st)
    psiG, psiI = ex.guide_vector(g, cl, st, "node"), ex.guide_vector(g, cl, st, "imp")
    pick = np.random.default_rng(2).choice(len(st), 200, replace=False)
    X = ex.spins(st[pick], 16)
    for gamma in (0.0, 0.5):
        eng = Engine(p, g, len(X), 0.1, gamma=gamma)
        eng.size(X)
        eng.compile(X)
        Hg, _, _ = ex.fixed_node_matrix(H, psiG, gamma)
        A = np.abs(psiI) * np.sign(psiG)
        np.testing.assert_allclose(eng.local(X)["EL"], (Hg[pick] @ A) / A[pick], rtol=1e-9, atol=1e-9)


def test_zero_variance_with_exact_guide(pyro16):
    """With the exact ground state as guide every walker's local energy is E0 exactly. (It still has sign-violating
    pairs on this frustrated model; ten Haaf: E_FN = E0 for the exact guide, and so is every E_L.)"""
    cl, st = pyro16
    p = gfmc.pyrochlore_xxz(cl, Jpm=-0.05)
    E0, v = ex.lowest(ex.problem_matrix(p, st))
    g = gfmc.TabulatedGuide(st, v)
    X = ex.spins(st[np.argsort(-np.abs(v))[:300]], 16)
    eng = Engine(p, g, len(X), 0.1)
    eng.size(X)
    eng.compile(X)
    loc = eng.local(X)
    np.testing.assert_allclose(loc["EL"], E0, atol=1e-8)
    assert loc["vadd"].max() > 0


def test_bulk_and_sign_rule_tables():
    """Hexagon parity of the U sign rule, eight-loop inner bonds off the loop, loop counts at 64 sites
    (64 hex, 96 eight, 192 chain, 576 site-sharing)."""
    cl = q.Cluster.named("pyrochlore:N=64")
    f = geo.sign_rule_f(cl)
    assert all(f[h].sum() % 2 == 1 for h in geo.hexagons(cl))
    lps = geo.loops(cl, 10)
    from collections import Counter
    assert Counter(t for _, t in lps) == {geo.HEX: 64, geo.EIGHT: 96, geo.TEN_CHAIN: 192, geo.TEN_SITE: 576}
    eight = [s for s, t in lps if t == geo.EIGHT][0]
    inner = geo.eight_inner_bonds(cl, eight)
    assert len(inner) == 2 and not set(sum(map(list, inner), [])) & set(eight)
    # U-sign parities of the loop classes: hex -1, eight +1, chain -1, site +1
    par = {t: {int((-1) ** f[s].sum()) for s, tt in lps if tt == t} for t in (0, 1, 2, 3)}
    assert par == {0: {-1}, 1: {1}, 3: {-1}, 2: {1}}


def test_bulk_local_energy_and_gradient():
    """Bulk model at 64 sites, separate node (U sign x loop Jastrow) and importance (hexagon Jastrow) guides: engine
    E_L = exact H_FN rows; the Hellmann-Feynman observable d vadd/d beta equals a finite difference of vadd."""
    cl = q.Cluster.named("pyrochlore:N=64")
    p = gfmc.bulk_model(cl, BULK_DEMO)
    beta = np.array([0.2, 0.1, -0.05, 0.3])
    X = gfmc.initial_walkers(p, 32, seed=4)

    def eng_for(b, grad):
        g = gfmc.Product(node=gfmc.SignRule("U") * gfmc.LoopJastrow(b), importance=gfmc.HexJastrow(0.15))
        e = Engine(p, g, len(X), 0.1, grad=grad)
        e.size(X)
        e.compile(X)
        return e

    e = eng_for(beta, True)
    gobs = np.asarray(e.grad_obs(e.to_device(X)))
    assert e.grad_names == ["beta_hex", "beta_eight", "beta_chain", "beta_site"]
    h = 1e-5
    for k in range(4):
        d = np.zeros(4)
        d[k] = h
        vp, vm = eng_for(beta + d, False).local(X)["vadd"], eng_for(beta - d, False).local(X)["vadd"]
        np.testing.assert_allclose(gobs[:, k], (vp - vm) / (2 * h), rtol=1e-5, atol=1e-10)


# ------------------------------------------------------------------------------------- runs
def _files(d):
    return open(os.path.join(d, "bins.jsonl")).read(), open(os.path.join(d, "summary.csv")).read()


def test_bit_identical_rerun_and_resume(tmp_path, pyro16):
    cl, _ = pyro16
    p = gfmc.pyrochlore_xxz(cl, Jpm=-0.05)
    g = gfmc.MonopolePenalty(0.5, sign="dress")
    kw = dict(walkers=64, dtau=0.5, n_eq=10, n_meas=60, L=(0, 5), fw=(0, 5), fw_obs=("cij", "mono"), fw_every=5,
              fw_L=5, fw_blocks=4, seed=9, checkpoint_every=7, **SMALL)
    a, b, c = (str(tmp_path / x) for x in "abc")
    gfmc.run(p, g, a, **kw)
    gfmc.run(p, g, b, **kw)
    assert _files(a) == _files(b)
    assert gfmc.run(p, g, c, stop_after=33, **kw) is None
    assert os.path.exists(os.path.join(c, "checkpoint.npz")) and not os.path.exists(os.path.join(c, "summary.csv"))
    gfmc.run(p, g, c, **kw)
    assert _files(a) == _files(c)
    za, zc = np.load(os.path.join(a, "fw_cij.npz")), np.load(os.path.join(c, "fw_cij.npz"))
    assert all(np.array_equal(za[k], zc[k]) for k in za.files)
    assert not os.path.exists(os.path.join(c, "checkpoint.npz"))
    with pytest.raises(FileExistsError):
        gfmc.run(p, g, a, **kw)
    man = json.load(open(os.path.join(a, "manifest.json")))
    assert man["program"] == "qmc-gfmc" and man["build"]["commit"] and man["device"] in ("cpu", "gpu")


def test_checkpoint_refuses_other_config(tmp_path, pyro16):
    cl, _ = pyro16
    p = gfmc.pyrochlore_xxz(cl, Jpm=0.05)
    g = gfmc.MonopolePenalty(0.5)
    d = str(tmp_path / "r")
    gfmc.run(p, g, d, walkers=32, dtau=0.5, n_eq=5, n_meas=40, L=(0,), nblock=4, stop_after=10, **SMALL)
    with pytest.raises(RuntimeError, match="different configuration"):
        gfmc.run(p, g, d, walkers=32, dtau=0.4, n_eq=5, n_meas=40, L=(0,), nblock=4, **SMALL)


def test_exact_energy_16_sites(tmp_path, pyro16):
    """Sign-free full XXZ at 16 sites, J± = +0.05: E(L) within 4 errors of the exact E0 (dense ED of the same problem)."""
    cl, st = pyro16
    p = gfmc.pyrochlore_xxz(cl, Jpm=0.05)
    E0 = ex.lowest(ex.problem_matrix(p, st))[0]
    res = gfmc.run(p, gfmc.MonopolePenalty(gfmc.default_monopole_a(0.05)), str(tmp_path / "r"), walkers=256,
                   dtau=1.0, n_eq=30, n_meas=300, L=(0, 10), seed=1, **SMALL)
    r = res["E"][-1]
    assert abs(r["E"] - E0) < 4 * r["err"] + 1e-4
    assert res["estimate_kind"].startswith("exact")


# -------------------------------------------------------------------------------- known failure modes
def test_trap_tiled_starts(tmp_path):
    """Walkers started on the 12 tiled cell states have no flippable hexagon and never relax near the Ising limit.
    The suite's start
    is the ice sampler: walkers are distinct and their flippable-hexagon share is that of the uniform ice ensemble."""
    cl = q.Cluster.named("pyrochlore:L=2")
    p = gfmc.pyrochlore_xxz(cl, Jpm=0.025)
    X = gfmc.initial_walkers(p, 256, seed=1)
    assert len({x.tobytes() for x in X}) == 256
    assert np.all(X.reshape(256, -1)[:, np.asarray(cl.tets)].sum(-1) == 0)
    hx = np.array(geo.hexagons(cl))
    share = (np.abs((X[:, hx] * geo.alternating(6)).sum(-1)) == 6).mean()
    tiled = q.IceSampler(cl)
    tiled.set_ordered()
    t = np.asarray(tiled.spins)
    tiled_share = (np.abs((t[hx] * geo.alternating(6)).sum(-1)) == 6).mean()
    assert share > 0.12 and tiled_share < share / 2, (share, tiled_share)


def test_trap_perturbative_guide_heavy_tail(tmp_path, pyro16):
    """The perturbative monopole penalty a = ln(1/J±)/2 makes the mixed estimator heavy-tailed (16 sites, J± = 0.1:
    the heavy-tailed weights bias the energy upward at any walker number). The default a = min(0.5, 0.2 ln(1/J±)) is
    used when none is given, and a run with the perturbative a carries the 'heavy-tail' flag."""
    cl, st = pyro16
    assert gfmc.default_monopole_a(0.1) == pytest.approx(min(0.5, 0.2 * np.log(10)))
    from qmc_suite.gfmc.cli import make_guide
    assert make_guide("monopole", {"Jpm": "0.1"}).a == pytest.approx(gfmc.default_monopole_a(0.1))
    p = gfmc.pyrochlore_xxz(cl, Jpm=0.1)
    kw = dict(walkers=512, dtau=1.0, n_eq=40, n_meas=300, L=(0, 20), seed=4, **SMALL)
    bad = gfmc.run(p, gfmc.MonopolePenalty(np.log(10) / 2), str(tmp_path / "bad"), **kw)
    good = gfmc.run(p, gfmc.MonopolePenalty(gfmc.default_monopole_a(0.1)), str(tmp_path / "good"), **kw)
    assert "heavy-tail" in bad["flags"] and "heavy-tail" not in good["flags"]
    assert bad["w_ratio_mean"] > 3 * good["w_ratio_mean"]


def test_trap_K0_is_not_a_gradient(tmp_path):
    """At K = 0 the estimator is the mixed one, not the gradient. Here lag 0 is
    labelled 'mixed' everywhere (result.json and summary.csv) and only K > 0 is labelled 'gradient' or 'pure'."""
    cl = q.Cluster.named("pyrochlore:N=64")
    p = gfmc.bulk_model(cl, BULK_DEMO)
    g = gfmc.Product(node=gfmc.SignRule("U") * gfmc.LoopJastrow((0.1, 0.0, 0.0, 0.0)), importance=gfmc.HexJastrow(0.1))
    d = str(tmp_path / "g")
    res = gfmc.run(p, g, d, walkers=64, dtau=20.0, n_eq=5, n_meas=40, L=(0,), nblock=4, grad=(0, 4), grad_every=2,
                   grad_L=2, grad_blocks=4, fw=(0, 4), fw_obs=("flip",), fw_every=2, fw_L=2, fw_blocks=4, seed=2,
                   **SMALL)
    labels = {r["K"]: r["label"] for r in res["forward_walking"]["grad"]}
    assert labels == {0: "mixed", 4: "gradient"}
    assert {r["K"]: r["label"] for r in res["forward_walking"]["flip"]} == {0: "mixed", 4: "pure"}
    rows = [r.split(",") for r in open(os.path.join(d, "summary.csv")).read().splitlines()[1:]]
    for r in rows:
        if r[0].startswith("beta_"):
            assert (r[6] == "mixed") == (r[1] == "0") and (r[6] == "gradient") == (r[1] != "0")


def test_fw_cij_obeys_ice_rule_per_block(tmp_path):
    """Ring model (ice manifold): every forward-walking C_ij block, mixed and pure, satisfies the ice rule on every
    tetrahedron t and site i, sum_{j in t} C_ij = 0 (C_ii = 1). So distance-shell averages of C are linearly
    dependent (at 1024 sites 3 C2 + 2 C3 + C4 + C5 = 1/3 exactly) and a Hotelling test over all of them is singular:
    float32 rounding of a reference along that direction alone fails it. Comparisons of shell averages drop the
    dependent shells."""
    cl = q.Cluster.named("pyrochlore:N=64")
    p = gfmc.ring_model(cl, K=1.0)
    d = str(tmp_path / "r")
    gfmc.run(p, gfmc.Uniform(), d, walkers=32, dtau=0.1, n_eq=5, n_meas=40, L=(0, 5), nblock=4, fw=(0, 10),
             fw_obs=("cij",), fw_every=5, fw_L=5, fw_blocks=4, seed=3, **SMALL)
    z = np.load(os.path.join(d, "fw_cij.npz"))
    A = np.zeros((len(cl.tets), cl.n))
    for t, tet in enumerate(cl.tets):
        A[t, list(tet)] = 1.0
    nblk = 0
    for K in (0, 10):
        for C in z[f"Cblocks_K{K}"]:
            if not np.all(np.isfinite(C)):
                continue
            C = C.astype(np.float64)
            np.testing.assert_allclose(np.diag(C), 1.0, atol=1e-6)
            np.testing.assert_allclose(C @ A.T, 0.0, atol=1e-5)
            nblk += 1
    assert nblk >= 4


def test_trap_pair_binding_b(pyro16):
    """Monopole-pair binding b != 0 makes monopole crystals. It is refused by default; when
    forced, its guide ratios are exact and runs carry the 'pair-binding' flag."""
    cl, st = pyro16
    with pytest.raises(ValueError, match="pair binding"):
        gfmc.MonopolePenalty(0.8, b=0.7)
    g = gfmc.MonopolePenalty(0.8, b=0.7, allow_pair_binding=True).bind(cl)
    assert gfmc.MonopolePenalty(0.8).b == 0
    # exact ratios: engine local energy with this guide = exact rows of H for J± > 0
    p = gfmc.pyrochlore_xxz(cl, Jpm=0.1)
    H = ex.problem_matrix(p, st)
    psi = ex.guide_vector(g, cl, st)
    pick = np.random.default_rng(1).choice(len(st), 100, replace=False)
    X = ex.spins(st[pick], 16)
    eng = Engine(p, g, len(X), 0.1)
    eng.size(X)
    eng.compile(X)
    np.testing.assert_allclose(eng.local(X)["EL"], (H[pick] @ psi) / psi[pick], rtol=1e-9)


def test_trap_pair_binding_flag(tmp_path, pyro16):
    cl, _ = pyro16
    p = gfmc.pyrochlore_xxz(cl, Jpm=0.1)
    res = gfmc.run(p, gfmc.MonopolePenalty(0.5, b=0.3, allow_pair_binding=True), str(tmp_path / "b"), walkers=32,
                   dtau=0.5, n_eq=5, n_meas=40, L=(0,), nblock=4, **SMALL)
    assert "pair-binding" in res["flags"]


def test_trap_silent_jax_cpu_fallback(tmp_path, pyro16):
    """On bad GPU nodes JAX fell back to the CPU with only a warning. device=gpu without a GPU must fail, and the
    platform used is recorded in every manifest."""
    cl, _ = pyro16
    p = gfmc.pyrochlore_xxz(cl, Jpm=0.05)
    if any(d.platform == "gpu" for d in jax.devices()):
        pytest.skip("a GPU is present: the refusal cannot be exercised here")
    with pytest.raises(RuntimeError, match="no GPU"):
        gfmc.run(p, gfmc.MonopolePenalty(0.5), str(tmp_path / "g"), device="gpu", walkers=8, n_meas=10, **SMALL)
    gfmc.run(p, gfmc.MonopolePenalty(0.5), str(tmp_path / "c"), device="cpu", walkers=16, n_eq=2, n_meas=30, L=(0,),
             nblock=4, **SMALL)
    assert json.load(open(tmp_path / "c" / "manifest.json"))["device"] == "cpu"


# ------------------------------------------------------------------------------------- population control
def test_window_noise_of_known_weights():
    """window_noise: for independent log wbar of sd s, log Gamma_L (L + 1 factors) has sd s sqrt(L + 1); the share of
    intervals carrying E(L) is ~1 for tiny noise and small for sd >> 1."""
    from qmc_suite.gfmc.estimators import window_noise
    rng = np.random.default_rng(3)
    for s, L in ((0.01, 20), (0.3, 50)):
        sd, share = window_noise(rng.normal(0.0, s, 20000), L)
        assert sd == pytest.approx(s * np.sqrt(L + 1), rel=0.1)
    assert window_noise(rng.normal(0.0, 0.01, 5000), 20)[1] > 0.99
    assert window_noise(rng.normal(0.0, 0.5, 5000), 50)[1] < 0.2
    assert np.isnan(window_noise(np.zeros(10), 20)[0])


def test_population_bias_flag(tmp_path):
    """During development the Heisenberg chain after the Marshall rotation with a uniform guide and 1024 walkers came out
    2.5-4.9 sigma above the Bethe ansatz at 32-128 sites; their log Gamma had sd 1.6-12 at the window used. A run in
    that regime (few walkers, long dtau) is flagged 'population-bias'; a controlled run on the same chain is not, and
    agrees with the Bethe ansatz."""
    from qmc_suite.exact import bethe_xxz_e0
    _, p = gfmc.chain_heisenberg(16)
    bad = gfmc.run(p, gfmc.Uniform(), str(tmp_path / "bad"), walkers=16, dtau=1.0, n_eq=10, n_meas=300, L=(0, 60),
                   seed=2, **SMALL)
    assert "population-bias" in bad["flags"] and bad["sd_log_gamma"] > 1.0
    good = gfmc.run(p, gfmc.Uniform(), str(tmp_path / "good"), walkers=512, dtau=0.25, n_eq=40, n_meas=600,
                    L=(0, 20), seed=2, **SMALL)
    assert "population-bias" not in good["flags"] and good["sd_log_gamma"] < 1.0
    assert 0 < good["ess_gamma_share"] <= 1 and good["window_L"] == 20
    r = good["E"][-1]
    assert abs(r["E"] - bethe_xxz_e0(16, 1.0)) < 4 * r["err"] + 2e-3


def test_given_start_walkers(tmp_path, pyro16):
    """run(X0=...) starts from the given walkers (for guides that vanish off a known support, e.g. a network's reference
    states): the same walkers as the default start give bit-identical bins and summary; the start enters the
    configuration hash; a wrong shape or a non-spin value is refused."""
    cl, _ = pyro16
    p = gfmc.pyrochlore_xxz(cl, Jpm=0.05)
    g = gfmc.MonopolePenalty(0.5)
    kw = dict(walkers=32, dtau=0.5, n_eq=5, n_meas=40, L=(0, 5), nblock=4, seed=5, **SMALL)
    gfmc.run(p, g, str(tmp_path / "a"), **kw)
    X0 = gfmc.initial_walkers(p, 32, 5)
    gfmc.run(p, g, str(tmp_path / "b"), X0=X0, **kw)
    assert _files(str(tmp_path / "a")) == _files(str(tmp_path / "b"))
    ma = json.load(open(tmp_path / "a" / "manifest.json"))
    mb = json.load(open(tmp_path / "b" / "manifest.json"))
    assert ma["config"]["init"] == "ice" and mb["config"]["init"].startswith("given:")
    assert ma["config_hash"] != mb["config_hash"]
    with pytest.raises(ValueError, match="X0 must be"):
        gfmc.run(p, g, str(tmp_path / "c"), X0=X0[:16], **kw)
    with pytest.raises(ValueError, match="X0 must be"):
        gfmc.run(p, g, str(tmp_path / "d"), X0=np.zeros_like(X0), **kw)


def test_sign_order_without_private_aliases(tmp_path, monkeypatch):
    """`qmc gfmc run ... sign_order=primitive_scan` (fixed node, U sign rule with its free variables in the
    primitive-scan site order) where Cluster.legacy_order does not exist, as in the public release, which leaves out
    the private _aliases.py that adds it. The run finishes and the sign rule is the one of
    Cluster.site_order("primitive_scan")."""
    monkeypatch.delattr(q.Cluster, "legacy_order", raising=False)
    cl = q.Cluster.named("pyrochlore:N=64")
    assert not hasattr(cl, "legacy_order")
    from qmc_suite.gfmc.cli import main
    d = tmp_path / "r"
    assert main(["run", "model=pyrochlore_xxz", "cluster=pyrochlore:N=64", "Jpm=-0.05", "guide=monopole:sign=U",
                 "sign_order=primitive_scan", "walkers=32", "dtau=0.5", "n_eq=2", "n_meas=8", "L=0", "nblock=4",
                 "seed=4", "device=cpu", "allow_dirty=1", "quiet=1", f"out={d}"]) == 0
    assert (d / "summary.csv").exists()
    g = gfmc.SignRule("U", order="primitive_scan").bind(cl)
    np.testing.assert_array_equal(g.f_used, geo.sign_rule_f(cl, cl.site_order("primitive_scan")))


def test_sign_order_names():
    """sign_order takes the name "primitive_scan" (recorded in the guide's label, which enters the run's configuration
    hash) or an explicit site list; any other name is refused, by the guides and by `qmc gfmc`, instead of being
    read as some order."""
    cl = q.Cluster.named("pyrochlore:L=1")
    assert gfmc.SignRule("U").label == "sign:U"
    assert gfmc.SignRule("U", order="primitive_scan").label == "sign:U:primitive_scan"
    perm = np.asarray(cl.site_order("primitive_scan"))
    np.testing.assert_array_equal(gfmc.SignRule("U", order=perm).bind(cl).f_used,
                                  gfmc.SignRule("U", order="primitive_scan").bind(cl).f_used)
    from qmc_suite.gfmc.cli import make_guide
    for bad in ("cubic", "primitive-scan", ""):
        with pytest.raises(ValueError, match="sign_order must be 'primitive_scan'"):
            gfmc.SignRule("U", order=bad)
        with pytest.raises(ValueError, match="sign_order must be 'primitive_scan'"):
            gfmc.MonopolePenalty(0.5, sign="U", order=bad)
        with pytest.raises(ValueError, match="sign_order must be 'primitive_scan'"):
            make_guide("monopole:sign=U", {"Jpm": "-0.05", "sign_order": bad})


def test_bulk_series_refused_without_private_module(tmp_path, monkeypatch):
    """The bulk model's series couplings are not part of the public release (its gfmc package lacks
    bulk_series_couplings, which only the private _series_private.py supplies). There `qmc gfmc model=bulk x= f=`
    stops with a message that names the couplings to give, instead of running some other model; the couplings given
    as numbers build the same problem as gfmc.bulk_model."""
    monkeypatch.delattr(gfmc, "bulk_series_couplings", raising=False)
    assert not hasattr(gfmc, "bulk_series_couplings")
    from qmc_suite.gfmc.cli import main, make_problem
    with pytest.raises(SystemExit, match="series couplings are not part of this release.*Khex= c7= nu_mean="):
        main(["run", "model=bulk", "cluster=pyrochlore:N=64", "x=-0.1", "f=0.5", "walkers=32", "n_meas=8",
              "device=cpu", "allow_dirty=1", "quiet=1", f"out={tmp_path / 'r'}"])
    assert not (tmp_path / "r").exists()
    kv = {"model": "bulk", "cluster": "pyrochlore:N=64", **{k: repr(v) for k, v in BULK_DEMO.items()}}
    _, p = make_problem(kv)
    ref = gfmc.bulk_model(q.Cluster.named("pyrochlore:N=64"), BULK_DEMO)
    assert p.couplings == BULK_DEMO and p.label == ref.label and p.hash == ref.hash


def test_cli_refuses_a_missing_model_size_or_coupling(tmp_path):
    """`qmc gfmc` fills in no model, size or coupling that was left out. `model=chain` without `L_chain=` ran a
    32-site chain, the other models without `cluster=` the 64-site pyrochlore cluster, a command without `model=` the
    pyrochlore XXZ model, and guide=monopole on a model without J± used a = 0.5. Each such command is refused, naming
    the key, before anything is planned or run. With the keys given, the problem is the one the Python constructors
    build (same label and hash), so those commands run as before."""
    from qmc_suite.gfmc.cli import MODELS, main, make_guide, make_problem
    msg = r"^L_chain= is required \(model=chain: the number of sites\); it has no default$"
    with pytest.raises(SystemExit, match=msg):
        main(["plan", "model=chain", "walkers=32"])
    with pytest.raises(SystemExit, match=r"^L_chain= is required"):
        main(["run", "model=chain", "walkers=32", "n_meas=8", "device=cpu", "allow_dirty=1", "quiet=1",
              f"out={tmp_path / 'r'}"])
    assert not (tmp_path / "r").exists()
    full = {"pyrochlore_xxz": {"cluster": "pyrochlore:L=1", "Jpm": "0.05"}, "ring": {"cluster": "pyrochlore:N=64"},
            "bulk": {"cluster": "pyrochlore:N=64", **{k: repr(v) for k, v in BULK_DEMO.items()}},
            "chain": {"L_chain": "8"}}
    assert sorted(full) == sorted(MODELS)
    for m, keys in full.items():
        for k in keys:
            with pytest.raises(SystemExit, match=rf"^{k}= is required \(.+\); it has no default$"):
                make_problem({"model": m, **{j: v for j, v in keys.items() if j != k}})
    with pytest.raises(SystemExit, match=r"^model= is required \(one of pyrochlore_xxz, ring, bulk, chain\)"):
        make_problem(full["pyrochlore_xxz"])
    with pytest.raises(SystemExit, match=r"^guide_minus= is required"):
        main(["bracket", "model=pyrochlore_xxz", "cluster=pyrochlore:L=1", "Jpm=0.05", f"out={tmp_path / 'b'}"])
    with pytest.raises(SystemExit, match=r"^Jpm= is required \(guide=monopole without a="):
        make_guide("monopole", {"model": "ring"})
    assert make_guide("monopole:a=0.4", {"model": "ring"}).label == gfmc.MonopolePenalty(0.4).label
    assert make_guide("monopole", {"Jpm": "0.05"}).label == gfmc.MonopolePenalty(gfmc.default_monopole_a(0.05)).label
    cl16, cl64 = q.Cluster.named("pyrochlore:L=1"), q.Cluster.named("pyrochlore:N=64")
    refs = {"pyrochlore_xxz": gfmc.pyrochlore_xxz(cl16, Jpm=0.05), "ring": gfmc.ring_model(cl64),
            "bulk": gfmc.bulk_model(cl64, BULK_DEMO), "chain": gfmc.chain_heisenberg(8)[1]}
    for m, keys in full.items():
        _, p = make_problem({"model": m, **keys})
        assert (p.label, p.hash) == (refs[m].label, refs[m].hash), m
    with pytest.raises(TypeError, match="Jpm"):
        gfmc.pyrochlore_xxz(cl16)


def test_cli_reads_every_key_through_given_or_a_shown_default():
    """The kind of fault behind the 32-site chain: a key=value read with a default the help does not state. In
    gfmc/cli.py every key is read through _given (left out: refused, naming the key) or _opt (the default in
    SHOWN_DEFAULTS): the source has no other kv.get(key, default) or kv[key], and every default in SHOWN_DEFAULTS is
    written in the help as key=value. A new silent default fails here."""
    import ast
    import inspect
    from qmc_suite.gfmc import cli
    bad = []
    for fn in ast.walk(ast.parse(inspect.getsource(cli))):
        if not isinstance(fn, ast.FunctionDef) or fn.name in ("_given", "_opt"):
            continue
        for n in ast.walk(fn):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and ast.unparse(n.func.value) == "kv" \
                    and n.func.attr in ("get", "pop", "setdefault") and len(n.args) + len(n.keywords) > 1:
                bad.append(f"line {n.lineno}: {ast.unparse(n)}")
            elif isinstance(n, ast.Subscript) and ast.unparse(n.value) == "kv" and isinstance(n.ctx, ast.Load):
                bad.append(f"line {n.lineno}: {ast.unparse(n)}")
    assert not bad, "read these keys with _given (no default) or _opt (a default the help states): " + "; ".join(bad)
    missing = [f"{k}={v}" for k, v in cli.SHOWN_DEFAULTS.items() if f"{k}={v}" not in cli.__doc__]
    assert not missing, f"defaults not written in the help: {missing}"
