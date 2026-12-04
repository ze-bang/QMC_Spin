"""Directed-loop SSE (SseXxz, qmc-sse): vertex tables, exact sampling distributions, every estimator against dense ED,
the Bethe ansatz and free fermions, refusals, and the qmc-sse run folder (determinism, resume, config files).

Pass rule for QMC vs exact (loose, because many sets are tested at once and the bins of one run carry the error): per observable over its temperatures chi^2 p >= 0.001 and no |z| > 4.5. Seeds are fixed, so the
tests are deterministic."""
import csv
import json
import math
import os
import subprocess
import time

import numpy as np
import pytest
from scipy.stats import chi2

import qmc_suite as q
from qmc_suite import ed, exact, sse

EIGHT = "pyrochlore:M=1,0,0;0,1,0;0,0,2"
SQUARE8 = "square:M=2,2,0;2,-2,0;0,0,1"


def agree(r, ex, keys, zmax=4.5, pmin=1e-3):
    for k in keys:
        z = (np.asarray(r[k][0]) - np.asarray(ex[k])) / np.asarray(r[k][1])
        z = np.ravel(z)
        p = chi2.sf(float(np.sum(z ** 2)), len(z))
        assert np.all(np.isfinite(z)) and np.max(np.abs(z)) <= zmax and p >= pmin, (k, np.round(z, 2), p)


def tet_model(J, t):
    b = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]
    m = q.Model(4)
    m.add("zz", b, [J] * 6)
    if t:
        m.add("hop", b, [t] * 6)
    return m


def sublattice_refs(ex, names, pyro=False):
    """G<a>_<b>, Czz<a>_<b> (symmetrised; a, b group names) and the pyrochlore combinations from exact.thermo."""
    G, C = ex["G"], ex["Czz"]
    for a in range(len(names)):
        for b in range(a, len(names)):
            ex[f"G{names[a]}_{names[b]}"] = 0.5 * (G[:, a, b] + G[:, b, a])
            ex[f"Czz{names[a]}_{names[b]}"] = 0.5 * (C[:, a, b] + C[:, b, a])
    if pyro:
        gs = np.array([np.trace(g) / 4 for g in G])
        gc = np.array([(g.sum() - np.trace(g)) / 12 for g in G])
        ex.update(Gs=gs, Gc=gc, chiE=4 * gs + 12 * gc, chi111=4 / 3 * (gs - gc))
    ex["En"] = ex["E"]
    return ex


def class_refs(cl, ex):
    """Exact class-resolved G and Czz in xxz_measure's class order (class = sub_i * N + j')."""
    N = cl.n
    ms = q.xxz_measure(cl, [])
    pc = np.asarray(ms.pair_class).reshape(N, N)
    out = {}
    for key in ("Gij", "Czzij"):
        A = ex[key]
        res = np.zeros((len(A), ms.nclass))
        cnt = np.zeros(ms.nclass)
        for i in range(N):
            for j in range(N):
                res[:, pc[i, j]] += A[:, i, j]
                cnt[pc[i, j]] += 1
        out[key] = res / cnt
    return out


# ---------------------------------------------------------------------------------------------------- vertex tables
@pytest.mark.parametrize("J,t,h", [(1.0, 0.5, 0.0), (1.0, 0.5, 0.4), (1.0, 0.2, 0.0), (0.0, 0.5, 0.0), (1.0, 0.04, 0.0),
                                   (-1.0, 0.3, 0.2), (0.3, 0.5, 1.5)])
def test_vertex_tables(J, t, h):
    """Directed-loop equations W(s) P(x|e,s) = W(s') P(e|x,s') hold exactly, probabilities are normalised, exits never
    lead to zero weight, and no (state, entrance) bounces with probability above the 0.25 target unless the cap is hit."""
    m = q.Model(2)
    m.add("zz", [[0, 1]], [J])
    m.add("hop", [[0, 1]], [t])
    if h:
        m.add("hz", [[0], [1]], [-h, -0.5 * h])
    tab = q.XxzTables(m, q.XxzMeasure(), -1.0)
    W = tab.weights(0)
    for s in range(16):
        if W[s] <= 0:
            continue
        for e in range(4):
            P = tab.exit_probs(0, s, e)
            assert abs(sum(P) - 1) < 1e-12
            for x in range(4):
                s2 = s if x == e else s ^ (1 << e) ^ (1 << x)
                if P[x] > 0:
                    assert W[s2] > 0
                    assert abs(W[s] * P[x] - W[s2] * tab.exit_probs(0, s2, x)[e]) < 1e-12
    Jt, tt, hi, hj, eps, C, bw, mb = tab.type_info(0)
    spread = max(W[s] for s in range(16) if ((s >> 2) & 3) == (s & 3)) - eps
    assert eps >= 0.1 * (spread + t) - 1e-12                       # the ergodicity floor
    assert mb <= 0.25 + 1e-9 or abs(eps - 4 * (spread + t)) < 1e-9


def test_vertex_eps_rule_known_cases():
    """Heisenberg antiferromagnet (after the gauge): no bounces at the floor 0.1; XY: eps = t/2 (no bounces); spin-ice
    pyrochlore bond (J = 1, t = 0.04): the bounce weight Jzz/2 - t is fixed, so eps rises until the bounce probability
    (0.5 - t)/(0.5 + eps) = 0.25, i.e. eps = 1.34."""
    for (J, t), e_exp, b_exp in [((1.0, 0.5), 0.1, 0.0), ((0.0, 0.5), 0.25, 0.0), ((1.0, 0.04), 1.34, 0.25)]:
        m = q.Model(2)
        m.add("zz", [[0, 1]], [J])
        m.add("hop", [[0, 1]], [t])
        info = q.XxzTables(m, q.XxzMeasure(), -1.0).type_info(0)
        assert abs(info[4] - e_exp) < 1e-9 and abs(info[7] - b_exp) < 1e-9, info


# ---------------------------------------------------------------------------------------------------- exact sampling
def exact_hist(m, shift, beta, nmax):
    """P(n, M_z) of the SSE: e^{-beta shift} beta^n / n! sum_{m in sector M} (shift - E_m)^n / Z."""
    H = ed.sparse_h(m, ed.basis(m.n)).toarray()
    Mz = np.array([bin(v).count("1") for v in range(1 << m.n)]) - m.n / 2
    P = {}
    for M in np.unique(Mz):
        idx = Mz == M
        a = shift - np.linalg.eigvalsh(H[np.ix_(idx, idx)])
        assert np.all(a > -1e-12)
        for n in range(nmax + 1):
            with np.errstate(divide="ignore"):
                lw = n * np.log(np.maximum(a, 0)) if n else np.zeros_like(a)
            P[(n, M)] = np.sum(np.exp(lw - math.lgamma(n + 1) + n * math.log(beta) - beta * shift))
    tot = sum(P.values())
    return {k: v / tot for k, v in P.items()}


@pytest.mark.parametrize("case", ["tet_trap", "ring4_gauge", "chain4_field", "pyro8"])
def test_exact_histogram(case):
    """The joint distribution of the operator number n and the magnetization M_z equals the exact SSE weights: a test
    of detailed balance and ergodicity of the diagonal update and the directed loops together. 'tet_trap' is the
    tetrahedron (J = 1, t = 0.5) on which eps = 0 is not ergodic (<n> 37 sigma low); the automatic eps must pass."""
    T, eps = 1.0, -1.0
    if case == "tet_trap":
        m = tet_model(1.0, 0.5)
    elif case == "ring4_gauge":
        m = q.xxz(q.Cluster.named("chain:L=4"), 1, 1.0, 1.0, 0.0)
        assert q.find_gauge(m)
    elif case == "chain4_field":
        m = q.xxz(q.Cluster.named("chain:L=4"), 1, 0.6, 1.0, 0.7)
        assert q.find_gauge(m)
        T = 0.5
    else:
        m = q.pyrochlore_xxz(q.Cluster.named(EIGHT), 1.0, 0.2)
    tab = q.XxzTables(m, q.XxzMeasure(), eps)
    beta = 1.0 / T
    r = q.Rng(11, 0)
    s = q.SseXxz(tab, beta)
    s.randomize(r)
    s.run(r, 2000, False)
    s.adapt = False
    names = tab.obs_names()
    nmeas, thin = 30000, 4
    rows = []
    for _ in range(nmeas):
        s.run(r, thin - 1, False)
        rows.append(s.run(r, 1, True)[0])
    x = np.array(rows)
    n = x[:, names.index("n")].astype(int)
    M = np.round(x[:, names.index("M")] * m.n * 2) / 2
    nmax = int(n.max())
    P = exact_hist(m, tab.shift, beta, nmax + 20)
    keys = [k for k in P if P[k] * nmeas > 5]
    obs = np.array([np.sum((n == k[0]) & (M == k[1])) for k in keys])
    exn = np.array([P[k] * nmeas for k in keys])
    c2 = float(np.sum((obs - exn) ** 2 / exn))
    assert chi2.sf(c2, len(keys)) >= 1e-3, (case, c2, len(keys))
    assert s.check() == ""


# ---------------------------------------------------------------------------------------------------- vs dense ED
def test_chain6_xxz_field_vs_ed():
    """6-site XXZ ring (Delta = 0.7, h = 0.3, Marshall gauge): E, C, M, chi_u, staggered chi and S(pi), stiffness,
    transverse chi_x, and the class-resolved G(r) and <S^z_0 S^z_r> = dense ED."""
    cl = q.Cluster.named("chain:L=6")
    m = q.xxz(cl, 1, 0.7, 1.0, 0.3)
    assert q.find_gauge(m)
    d = q.bond_displacements(cl, 1)
    ms = q.xxz_measure(cl, d)
    Ts = [0.3, 0.6, 1.5]
    ex = sublattice_refs(exact.thermo(m, Ts, stagger=ms.stagger, hop_disp=d, dim=1), ["all"])
    cr = class_refs(cl, ex)
    r = sse.simulate(m, Ts, 40000, 2000, seed=4, measure=ms, corr=True)
    agree(r, ex, ["E", "En", "C", "M", "chiu", "chis", "Ss", "rhos", "chix", "Gall_all", "Czzall_all"])
    zg = (r["Gcls"] - cr["Gij"]) / r["dGcls"]
    zc = (r["Czzcls"] - cr["Czzij"]) / np.where(r["dCzzcls"] > 0, r["dCzzcls"], np.inf)
    assert np.max(np.abs(zg)) < 4.5 and np.max(np.abs(zc)) < 4.5, (np.round(zg, 1), np.round(zc, 1))
    assert np.all(r["aborts"] == 0)


def test_square8_heisenberg_vs_ed():
    """Tilted 8-site square cluster (superlattice (2,2), (2,-2)), Heisenberg antiferromagnet in a field h = 0.2: E, C,
    M, chi_u, chi_s, S(pi,pi), stiffness (2D windings), chi_x = dense ED."""
    cl = q.Cluster.named(SQUARE8)
    m = q.xxz(cl, 1, 1.0, 1.0, 0.2)
    assert q.find_gauge(m)
    d = q.bond_displacements(cl, 1)
    ms = q.xxz_measure(cl, d)
    Ts = [0.2, 0.5, 1.5]
    ex = sublattice_refs(exact.thermo(m, Ts, stagger=ms.stagger, hop_disp=d, dim=2), ["all"])
    r = sse.simulate(m, Ts, 40000, 2000, seed=3, measure=ms)
    agree(r, ex, ["E", "En", "C", "M", "chiu", "chis", "Ss", "rhos", "chix"])


@pytest.mark.parametrize("Jpm,Ts", [(0.04, [0.1, 0.3, 1.0]), (0.2, [0.1, 0.3, 1.0])])
def test_pyrochlore8_vs_ed(Jpm, Ts):
    """8-site pyrochlore XXZ (every site pair joined by two bond images): E, C, stiffness, and the directed-loop
    Green's functions G_same, G_cross, chi_E, chi_111, all sublattice G<a>_<b> and Czz<a>_<b> = dense ED, including
    the spin-ice regime (J+- = 0.04, T = 0.1). The G estimator is right-skewed there (rare long loops), hence the
    long run."""
    cl = q.Cluster.named(EIGHT)
    m = q.pyrochlore_xxz(cl, 1.0, Jpm)
    d = q.pyrochlore_bond_displacements(cl)
    ms = q.xxz_measure(cl, d)
    ex = sublattice_refs(exact.thermo(m, Ts, hop_disp=d, dim=3, groups=list(cl.sub)), ["0", "1", "2", "3"], pyro=True)
    r = sse.simulate(m, Ts, 120000, 3000, seed=2, measure=ms)
    keys = ["E", "En", "C", "rhos", "chix", "Gs", "Gc", "chiE", "chi111"]
    keys += [f"G{a}_{b}" for a in range(4) for b in range(a, 4)] + [f"Czz{a}_{b}" for a in range(4) for b in range(a, 4)]
    agree(r, ex, keys)


# ---------------------------------------------------------------------------------------------- exact-reference formulas
def test_reference_formulas_vs_ed():
    """The exact references used by the validation are themselves exact: Bethe-ansatz E0 of XXZ rings (Delta = 1, 0.5, -0.5)
    and the parity-projected free-fermion E(T), C(T) of XX rings (both signs of J, L = 0 and 2 mod 4) = dense ED."""
    for L in (6, 8, 10):
        cl = q.Cluster.named(f"chain:L={L}")
        for D in (1.0, 0.5, -0.5):
            H = ed.sparse_h(q.xxz(cl, 1, D, 1.0), ed.basis(L)).toarray()
            assert abs(exact.bethe_xxz_e0(L, D) - np.linalg.eigvalsh(H)[0]) < 1e-9, (L, D)
        for J in (1.0, -1.0):
            Ts = [0.05, 0.3, 2.0]
            ex = exact.thermo(q.xxz(cl, 1, 0.0, J), Ts)
            E, C = exact.xx_chain(L, Ts, J)
            assert np.max(np.abs(E - ex["E"])) < 1e-10 and np.max(np.abs(C - ex["C"])) < 1e-9, (L, J)


def test_bethe_sectors_and_ground_state_temperature():
    """Bethe ansatz with M < L/2 flipped spins = the lowest ED level at S^z = L/2 - M, and the gap it gives sets the
    temperature of a ground-state comparison: at Delta = -0.5 the S^z = +-1 gap is only 0.68/L, so at beta = 4L the
    ring is not in its ground state (E/N shifted by the two-level amount, here 5.4e-4 at L = 12 = dense ED's thermal
    shift). If the development tree's validation parameters are present, their Bethe points must all have a
    negligible shift."""
    import importlib.util
    for L in (6, 8, 10, 12):
        cl = q.Cluster.named(f"chain:L={L}")
        for D in (1.0, 0.5, -0.5):
            m = q.xxz(cl, 1, D, 1.0)
            for M in (L // 2 - 1, L // 2 - 2):
                e = np.linalg.eigvalsh(ed.sparse_h(m, ed.basis(L, n_up=L - M)).toarray())[0]
                assert abs(exact.bethe_xxz_e0(L, D, M=M) - e) < 1e-9, (L, D, M)
    L, D = 12, -0.5
    beta = 4.0 * L
    e0 = exact.bethe_xxz_e0(L, D)
    gap = exact.bethe_xxz_e0(L, D, M=L // 2 - 1) - e0
    assert 0.6 < gap * L < 0.75                                     # gap * L -> 0.68 (x = 1/6, v = 0.65)
    w = 2 * np.exp(-beta * gap)
    two_level = w * gap / (1 + w) / L
    ed_shift = exact.thermo(q.xxz(q.Cluster.named(f"chain:L={L}"), 1, D, 1.0), [1 / beta])["E"][0] - e0 / L
    assert two_level > 4e-4 and abs(ed_shift - two_level) < 0.01 * two_level, (ed_shift, two_level)
    params = os.path.join(os.path.dirname(__file__), "..", "..", "validation", "sse", "params.py")
    if not os.path.exists(params):
        return
    spec = importlib.util.spec_from_file_location("sse_val_params", params)
    P = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(P)
    for p in P.BETHE:
        e0 = exact.bethe_xxz_e0(p["L"], p["Delta"])
        gap = exact.bethe_xxz_e0(p["L"], p["Delta"], M=p["L"] // 2 - 1) - e0
        w = 2 * np.exp(-p["beta"] * gap)
        assert w * gap / (1 + w) / p["L"] < 2.5e-7, p                # < 0.05 of the smallest error there (5e-6)


def test_heisenberg_and_xxz_chain_vs_bethe():
    """16-site rings at beta = 40 (finite-size gap ~0.3, so the ground state to < 1e-6): E/N = Bethe ansatz for the
    Heisenberg (Delta = 1) and XXZ (Delta = 0.5) chains."""
    for D in (1.0, 0.5):
        cl = q.Cluster.named("chain:L=16")
        m = q.xxz(cl, 1, D, 1.0)
        assert q.find_gauge(m)
        r = sse.simulate(m, [1 / 40.0], 20000, 2000, seed=5)
        e0 = exact.bethe_xxz_e0(16, D) / 16
        z = (r["E"][0][0] - e0) / r["E"][1][0]
        assert abs(z) < 4.5, (D, r["E"][0][0], e0, z)


def test_xx_chain_vs_free_fermions():
    """XX rings of 16 and 18 sites (both Jordan-Wigner parity structures): E(T), C(T) = the projected free-fermion
    result; no bounces with the automatic eps = t/2."""
    for L in (16, 18):
        Ts = [0.1, 0.3, 1.0]
        m = q.xxz(q.Cluster.named(f"chain:L={L}"), 1, 0.0, 1.0)
        assert q.find_gauge(m)
        E, C = exact.xx_chain(L, Ts, 1.0)
        r = sse.simulate(m, Ts, 30000, 2000, seed=6)
        agree(r, {"E": E, "En": E, "C": C}, ["E", "En", "C"])
        assert np.all(r["bounce"] == 0)


# ---------------------------------------------------------------------------------------------------- refusals
def test_refusals():
    """A sign problem no gauge removes (triangular Heisenberg antiferromagnet) is refused with the offending term;
    hx, loop terms and constrained Hilbert spaces are refused, never dropped."""
    tri = q.xxz(q.Cluster.named("triangular:L=3"), 1, 1.0, 1.0)
    assert not q.find_gauge(tri)
    with pytest.raises(ValueError, match="sign problem"):
        q.XxzTables(tri, q.XxzMeasure(), -1.0)
    m = q.pyrochlore_xxz(q.Cluster.named("pyrochlore:L=1"), 1.0, 0.04, 0.0, 0.01)
    with pytest.raises(ValueError, match="hx"):
        q.XxzTables(m, q.XxzMeasure(), -1.0)
    m = q.Model(4)
    m.add("loop", [[0, 1, 2, 3]], [0.1])
    with pytest.raises(ValueError, match="loop"):
        q.XxzTables(m, q.XxzMeasure(), -1.0)
    m = q.xxz(q.Cluster.named("chain:L=4"), 1, 1.0, -1.0)
    m.hilbert = "fixed_sz"
    with pytest.raises(ValueError, match="hilbert"):
        q.XxzTables(m, q.XxzMeasure(), -1.0)


# ---------------------------------------------------------------------------------------------------- qmc-sse runs
def run(prog, out, *args, check=True):
    p = subprocess.run([prog, f"out={out}", *args], capture_output=True, text=True)
    if check:
        assert p.returncode == 0, p.stderr
    return p


def test_qmc_sse_run_folder(qmc_sse, tmp_path):
    """qmc-sse: provenance line, outputs, bit-identical for any thread count, kill + resume = uninterrupted, refuses
    to overwrite, a config file means the same as the command line, sign problems are refused."""
    base = ["model=pyrochlore", "cluster=pyrochlore:L=1", "Jpm=0.05", "T=0.1,0.3,1", "sweeps=2000", "therm=200", "bin=20",
            "seed=9", "allow_dirty=1"]
    a, b, c, d = (str(tmp_path / x) for x in "abcd")
    p = run(qmc_sse, a, *base, "threads=1")
    assert p.stdout.startswith("# build: qmc-sse commit=")
    run(qmc_sse, b, *base, "threads=3")
    for f in ("bins.jsonl", "thermo.csv", "corr.csv", "loops.csv", "vertex.txt"):
        assert open(os.path.join(a, f)).read() == open(os.path.join(b, f)).read(), f
    run(qmc_sse, c, *base, "stop_after=700")
    run(qmc_sse, c, *base, "resume=1", "threads=2")
    for f in ("bins.jsonl", "thermo.csv", "corr.csv", "loops.csv"):
        assert open(os.path.join(a, f)).read() == open(os.path.join(c, f)).read(), f
    assert run(qmc_sse, a, *base, check=False).returncode != 0          # refuses to overwrite
    cfg = tmp_path / "run.toml"
    cfg.write_text('# same run as a\nmodel = "pyrochlore"\ncluster = "pyrochlore:L=1"\nJpm = 0.05\nT = [0.1, 0.3, 1]\n'
                   "sweeps = 2000\ntherm = 200\nbin = 20\nseed = 9\nallow_dirty = true\n")
    run(qmc_sse, d, f"config={cfg}")
    assert open(os.path.join(a, "bins.jsonl")).read() == open(os.path.join(d, "bins.jsonl")).read()
    man = json.load(open(os.path.join(a, "manifest.json")))
    assert man["status"] == "complete" and man["program"] == "qmc-sse" and "Gs" in man["observables"]
    head = open(os.path.join(a, "thermo.csv")).readline().strip().split(",")
    assert {"Gs", "Gc", "chiE", "chi111", "C", "chiu"} <= set(head)
    bad = run(qmc_sse, str(tmp_path / "e"), "model=xxz", "cluster=triangular:L=3", "Jxy=1", "T=1", "sweeps=10", "therm=1",
              "allow_dirty=1", check=False)
    assert bad.returncode != 0 and "sign problem" in bad.stderr


def test_qmc_sse_resume_in_thermalization(qmc_sse, tmp_path):
    """A run stopped or killed during thermalization resumes to the output of the uninterrupted run: thermalization
    writes checkpoints every ckpt_every * bin sweeps, and they hold the state of the loop-number adaptation.
    QMC_SSE_PROGRESS=<k> prints one progress line per temperature every k sweeps and changes no file."""
    base = ["model=pyrochlore", "cluster=pyrochlore:L=1", "Jpm=0.05", "T=0.1,0.5", "sweeps=400", "therm=600", "bin=20",
            "ckpt_every=5", "seed=4", "allow_dirty=1"]
    files = ("bins.jsonl", "thermo.csv", "corr.csv", "loops.csv")
    a, c, d = (str(tmp_path / x) for x in "acd")
    run(qmc_sse, a, *base)
    run(qmc_sse, c, *base, "stop_after=250")          # checkpoints at sweeps 100, 200 (thermalization) and 250
    run(qmc_sse, c, *base, "resume=1")
    for f in files:
        assert open(os.path.join(a, f)).read() == open(os.path.join(c, f)).read(), f
    p = subprocess.run([qmc_sse, f"out={d}", *base], capture_output=True, text=True,
                       env={**os.environ, "QMC_SSE_PROGRESS": "100"})
    assert p.returncode == 0, p.stderr
    for f in files:
        assert open(os.path.join(a, f)).read() == open(os.path.join(d, f)).read(), f
    lines = [x for x in p.stderr.splitlines() if x.startswith("# progress ")]
    assert len(lines) == 2 * 10 and "phase=therm" in lines[0] and "phase=meas" in lines[-1] and " hist=" in lines[0]
    # killed in a long thermalization (no stop_after): resumes from the last periodic checkpoint
    long = ["model=pyrochlore", "cluster=pyrochlore:L=1", "Jpm=0.05", "T=0.3", "sweeps=200", "therm=200000", "bin=10",
            "ckpt_every=10", "seed=6", "allow_dirty=1"]
    e, g = str(tmp_path / "e"), str(tmp_path / "g")
    run(qmc_sse, e, *long)
    proc = subprocess.Popen([qmc_sse, f"out={g}", *long], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ck, t0 = os.path.join(g, "checkpoint", "state.bin"), time.time()
    while not os.path.exists(ck) and proc.poll() is None and time.time() - t0 < 60:
        time.sleep(0.002)
    proc.kill()
    proc.wait()
    if json.load(open(os.path.join(g, "manifest.json")))["status"] == "complete":
        pytest.skip("the run ended before it could be killed")
    assert os.path.exists(ck)
    run(qmc_sse, g, *long, "resume=1")
    for f in files:
        assert open(os.path.join(e, f)).read() == open(os.path.join(g, f)).read(), f


def _slot_bins(run_dir, names, k):
    """Rows (bins) of the raw observables `names` of slot k from a run folder's bins.jsonl."""
    rows = [json.loads(l) for l in open(os.path.join(run_dir, "bins.jsonl"))]
    return np.array([[x[f"{n}@{k}"] for n in names] for x in rows if f"{names[0]}@{k}" in x])


def test_qmc_sse_thermo_uses_every_bin(qmc_sse, tmp_path):
    """Regression: C and chiu in thermo.csv and summary.csv once came from the first 32 * floor(nb / 32) bins only (here 40 bins: 8 dropped). Every bin must enter:
    both columns and their errors equal analysis.block_jackknife over all bins of bins.jsonl."""
    from qmc_suite.analysis import block_jackknife
    a, N = str(tmp_path / "a"), 8
    run(qmc_sse, a, "model=xxz", f"cluster=chain:L={N}", "Jz=1", "Jxy=1", "T=0.3,1", "sweeps=2000", "therm=200",
        "bin=50", "seed=4", "allow_dirty=1")
    rows = list(csv.DictReader(open(os.path.join(a, "thermo.csv"))))
    t = {k: np.array([float(r[k]) for r in rows]) for k in ("T", "C", "dC", "chiu", "dchiu")}
    summ = {(int(r["slot"]), r["observable"]): r for r in csv.DictReader(open(os.path.join(a, "summary.csv")))}
    for k, T in enumerate(t["T"]):
        B = _slot_bins(a, ["n", "n2", "M", "M2"], k)
        assert len(B) == 40
        fC = lambda m: (m[1] - m[0] ** 2 - m[0]) / N
        fX = lambda m: (m[3] - N * m[2] ** 2) / T
        for nm, f in (("C", fC), ("chiu", fX)):
            v, e = block_jackknife(B, f)
            scale = abs(B[:, 1].mean()) / N if nm == "C" else abs(B[:, 3].mean()) / T     # cancellation in f
            assert abs(t[nm][k] - v) < 1e-12 * scale, (nm, T, t[nm][k], v)
            assert abs(t["d" + nm][k] - e) < 1e-6 * e, (nm, T, t["d" + nm][k], e)
            assert float(summ[(k, nm)]["mean"]) == t[nm][k] and float(summ[(k, nm)]["error"]) == t["d" + nm][k]
            # the case bites: the first 32 bins alone give a different value
            assert abs(f(B[:32].mean(0)) - v) > 1e-6 * scale, (nm, T)
