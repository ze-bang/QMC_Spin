"""Further-neighbour Ising couplings of the pyrochlore (J2, J3a, J3b; all S^z S^z along the local axes) in the
SSE-Ising engine and qmc-tfim.

Geometry is checked independently of the engine's rule: positions, periodic boxes and the midpoint test are done here
in numpy. Energies are checked against hand counts and exact enumeration; QMC numbers against exact ones with the
same thresholds as test_tfim.py (chi^2 p >= 0.001 and no |z| > 4.5). Seeds are fixed, so the tests are deterministic."""
import os
import subprocess

import numpy as np
import pytest
from scipy.stats import chi2

import qmc_suite as q
from qmc_suite import tfim

RNN = np.sqrt(2) / 4                     # nearest-neighbour distance (cubic lattice constant 1)
SHELL = {"J2": (np.sqrt(3) * RNN, 12), "J3a": (2 * RNN, 6), "J3b": (2 * RNN, 6)}
EIGHT = "pyrochlore:M=1,0,0;0,1,0;0,0,2"


def wrap(d, L):
    """Minimum image in the periodic L x L x L box of pyrochlore:L=<L> (L conventional cubes of side 1)."""
    return d - L * np.round(d / L)


def further(cl, kind):
    ij, d = q.pyrochlore_further_bonds(cl, kind)
    return [tuple(x) for x in ij], np.asarray(d, float)


@pytest.mark.parametrize("L", [2, 3])
def test_bond_counts_and_chain_hexagon_split(L):
    """Per site 12 (J2), 6 (J3a), 6 (J3b) bonds to as many distinct partners, at the right distances, on the right
    sublattices; J3a = a site at the midpoint (that site is a nearest neighbour of both ends), J3b = no site there;
    J3a + J3b = shell 3, J2 = shell 2; no pair in two classes or also a nearest-neighbour pair."""
    cl = q.Cluster.named(f"pyrochlore:L={L}")
    pos, sub, n = np.asarray(cl.pos), np.asarray(cl.sub), cl.n
    nn = {frozenset(p) for p in cl.bonds(1)[0]}
    seen = set(nn)
    for kind, (dist, per) in SHELL.items():
        ij, d = further(cl, kind)
        assert len(ij) == per * n // 2
        count, partners = np.zeros(n, int), [set() for _ in range(n)]
        for (i, j), dv in zip(ij, d):
            assert abs(np.linalg.norm(dv) - dist) < 1e-9
            assert np.allclose(wrap(pos[j] - pos[i] - dv, L), 0, atol=1e-9)          # an image of i -> j
            assert (sub[i] != sub[j]) if kind == "J2" else (sub[i] == sub[j])
            count[[i, j]] += 1
            partners[i].add(j)
            partners[j].add(i)
            if kind != "J2":                                                       # the midpoint rule
                hit = np.nonzero(np.all(np.abs(wrap(pos - (pos[i] + dv / 2), L)) < 1e-9, axis=1))[0]
                if kind == "J3a":
                    assert len(hit) == 1 and {frozenset((i, hit[0])), frozenset((hit[0], j))} <= nn, (i, j, dv)
                else:
                    assert len(hit) == 0, (i, j, dv)
        assert np.all(count == per) and all(len(p) == per for p in partners), kind
        if kind == "J2":                                                           # 4 on each other sublattice
            for i in range(n):
                assert sorted(np.bincount(sub[list(partners[i])], minlength=4)) == [0, 4, 4, 4]
        pairs = {frozenset(p) for p in ij}
        assert len(pairs) == len(ij) and not pairs & seen, kind
        seen |= pairs
    assert sorted(further(cl, "J2")[0]) == sorted(map(tuple, cl.bonds(2)[0]))
    assert sorted(further(cl, "J3a")[0] + further(cl, "J3b")[0]) == sorted(map(tuple, cl.bonds(3)[0]))


def test_small_clusters():
    """16-site cube: every site still has 12, 6, 6 bond entries (image multiplicity, as Cluster.bonds), to 6, 3, 3
    distinct partners, and a J3a pair is also a J3b pair. The 8-site cluster is too small (a site is its own
    shell-3 image) and is refused."""
    cl = q.Cluster.named("pyrochlore:L=1")
    for kind, (_, per) in SHELL.items():
        ij, _ = further(cl, kind)
        count = np.bincount(np.ravel(ij), minlength=cl.n)
        partners = [{j for a, b in ij for i, j in ((a, b), (b, a)) if i == s} for s in range(cl.n)]
        assert np.all(count == per) and all(len(p) == per // 2 for p in partners), kind
    assert {frozenset(p) for p in further(cl, "J3a")[0]} == {frozenset(p) for p in further(cl, "J3b")[0]}
    with pytest.raises(Exception, match="too small"):
        q.pyrochlore_further_bonds(q.Cluster.named(EIGHT), "J3a")
    with pytest.raises(Exception, match="J2, J3a or J3b"):
        q.pyrochlore_further_bonds(cl, "J4")


JS = dict(J2=0.5, J3a=-0.3, J3b=0.2)


@pytest.mark.parametrize("L", [1, 2])
def test_hand_count_aiao_and_q0(L):
    """Delta = 0, h = 0: the engine's energy of all-in-all-out (every local S^z = +1/2) is
    3/4 (Jzz + 2 J2 + J3a + J3b) per site, and of the q = 0 two-in-two-out state (sublattices 0, 1 up, 2, 3 down)
    -Jzz/4 - J2/2 + 3/4 (J3a + J3b); bond classes per tetrahedron: J2 x (3 | -1), J3a, J3b x 3/2 in both states."""
    Jzz = 2.2664
    cl = q.Cluster.named(f"pyrochlore:L={L}")
    m = q.pyrochlore_rtfim(cl, Jzz, 0.0, [1, 1, 1], [0.0] * cl.n, **JS)
    ms = q.pyrochlore_rtfim_measure(cl, [1, 1, 1], **JS)
    assert list(ms.class_names) == ["apex", "kag", "J2", "J3a", "J3b"]
    tab = q.IsingTables(m, [list(t) for t in cl.tets], ms)
    names = tab.obs_names()
    sub = np.asarray(cl.sub)
    J2, J3a, J3b = JS["J2"], JS["J3a"], JS["J3b"]
    cases = [(np.ones(cl.n, int), 0.75 * (Jzz + 2 * J2 + J3a + J3b), 3 * J2),
             ((sub < 2).astype(int), -Jzz / 4 - J2 / 2 + 0.75 * (J3a + J3b), -J2)]
    for state, E, eJ2 in cases:
        r = q.SseIsing(tab, 1.0)
        r.spin = [int(x) for x in state]
        o = dict(zip(names, r.measure()))
        assert abs(o["E"] - E) < 1e-12, (o["E"], E)
        assert abs(o["EJ2"] - eJ2) < 1e-12 and abs(o["EJ3a"] - 1.5 * J3a) < 1e-12 and abs(o["EJ3b"] - 1.5 * J3b) < 1e-12
        assert abs(sum(o["E" + c] for c in ms.class_names) / 2 - E) < 1e-12
        if cl.n <= 64:                                                  # the model's own matrix elements agree
            code = np.array([sum(int(b) << i for i, b in enumerate(state))], dtype=np.uint64)
            assert abs(m.matrix_elements(code, allow_leak=True)[0][0] / cl.n - E) < 1e-12


def test_class_energies_of_random_states():
    """Where the chain/hexagon split changes energies (from L = 2 on; on the 16-site cube every J3a pair is also a J3b
    pair with the same images, so there only J3a + J3b matters): the engine's EJ2, EJ3a, EJ3b and E of random Ising
    states (h, Delta = 0) = sums over shell 2 and over shell 3 split here by the midpoint rule, in numpy."""
    L = 2
    cl = q.Cluster.named(f"pyrochlore:L={L}")
    pos, n = np.asarray(cl.pos), cl.n
    m = q.pyrochlore_rtfim(cl, 1.3, 0.0, [1, 1, 1], [0.0] * n, **JS)
    ms = q.pyrochlore_rtfim_measure(cl, [1, 1, 1], **JS)
    tab = q.IsingTables(m, [list(t) for t in cl.tets], ms)
    names = tab.obs_names()
    sets = {"J2": [tuple(p) for p in cl.bonds(2)[0]], "J3a": [], "J3b": []}
    for (i, j), dv in zip(*cl.bonds(3)):
        mid = np.any(np.all(np.abs(wrap(pos - (pos[i] + np.asarray(dv) / 2), L)) < 1e-9, axis=1))
        sets["J3a" if mid else "J3b"].append((i, j))
    nnb = [tuple(p) for p in cl.bonds(1)[0]]
    g = np.random.default_rng(5)
    differ = 0
    for _ in range(5):
        st = g.integers(0, 2, n)
        s = st - 0.5
        r = q.SseIsing(tab, 1.0)
        r.spin = [int(x) for x in st]
        o = dict(zip(names, r.measure()))
        tot = 1.3 * sum(s[i] * s[j] for i, j in nnb)
        for k, prs in sets.items():
            e = JS[k] * sum(s[i] * s[j] for i, j in prs)
            tot += e
            assert abs(o["E" + k] - e / (n / 2)) < 1e-12, k
        assert abs(o["E"] - tot / n) < 1e-12
        differ += abs(o["EJ3a"] / JS["J3a"] - o["EJ3b"] / JS["J3b"]) > 1e-3
    assert differ >= 3          # the split matters here (the two sums coincide in ~9 % of random L = 2 states)


def test_zero_couplings_add_nothing():
    """J2 = J3a = J3b = 0 gives the same model (hash) and measurement as before the options existed."""
    cl = q.Cluster.named("pyrochlore:L=2")
    d = list(np.linspace(0.1, 1.0, cl.n))
    assert q.pyrochlore_rtfim(cl, 1.0, 0.5, [1, 1, 1], d, J2=0, J3a=0, J3b=0).hash() == \
        q.pyrochlore_rtfim(cl, 1.0, 0.5, [1, 1, 1], d).hash()
    a, b = q.pyrochlore_rtfim_measure(cl, [1, 1, 1], J2=0.0), q.pyrochlore_rtfim_measure(cl, [1, 1, 1])
    assert list(a.zzclass) == list(b.zzclass) and list(a.class_names) == list(b.class_names) == ["apex", "kag"]
    m = q.pyrochlore_rtfim(cl, 1.0, 0.5, [1, 1, 1], d, J3b=0.7)
    ms = q.pyrochlore_rtfim_measure(cl, [1, 1, 1], J3b=0.7)
    assert list(ms.class_names) == ["apex", "kag", "J3b"] and len(ms.zzclass) == 6 * cl.n // 2 + 3 * cl.n
    q.IsingTables(m, [list(t) for t in cl.tets], ms)                    # one class entry per zz object
    with pytest.raises(Exception, match="zzclass"):
        q.IsingTables(m, [list(t) for t in cl.tets], q.pyrochlore_rtfim_measure(cl, [1, 1, 1]))


def agree(r, ex, keys):
    for k in keys:
        z = (np.asarray(r[k][0]) - np.asarray(ex[k])) / np.asarray(r[k][1])
        p = chi2.sf(float(np.sum(z ** 2)), len(z))
        assert np.all(np.isfinite(z)) and np.max(np.abs(z)) <= 4.5 and p >= 0.001, (k, np.round(z, 2), p)


def test_tetrahedra_plus_bond_plaquettes_vs_ed():
    """Engine path the further couplings take: tetrahedron plaquettes plus two-site plaquettes for bonds outside any
    tetrahedron (here the same-sublattice pairs of the 8-site cluster, couplings of both signs in two extra classes),
    random Delta_i and a [111] field: every estimator = dense ED."""
    cl = q.Cluster.named(EIGHT)
    g = np.random.default_rng(11)
    m = q.pyrochlore_rtfim(cl, 1.0, 0.8, [1, 1, 1], list(g.uniform(0.2, 1.2, cl.n)))
    ms = q.pyrochlore_rtfim_measure(cl, [1, 1, 1])
    nn = {frozenset(p) for p in cl.bonds(1)[0]}
    extra = [[i, j] for i in range(cl.n) for j in range(i + 1, cl.n) if frozenset((i, j)) not in nn]
    assert len(extra) >= 2
    J = [0.4 if k % 2 else -0.25 for k in range(len(extra))]
    m.add("zz", extra, J)
    ms.zzclass = list(ms.zzclass) + [2 + k % 2 for k in range(len(extra))]
    ms.class_names = list(ms.class_names) + ["Xa", "Xb"]
    Ts = [0.15, 0.4, 1.0, 3.0]
    ex = tfim.exact_thermo(m, Ts, ms)
    ex["En"] = ex["E"]
    r = tfim.simulate(m, Ts, 20000, 1000, seed=7, plaquettes=[list(t) for t in cl.tets], measure=ms, pt=False)
    agree(r, ex, ["E", "En", "C", "M", "dMdT", "Eapex", "Ekag", "EXa", "EXb", "Sz0", "Sz1", "Sx0", "Ex"])


def classical_exact(m, ms, Ts):
    """Exact enumeration of a diagonal (Delta = 0) model: E, C per site, M, bond classes per cnorm."""
    zz, hz, _ = tfim._model_arrays(m)
    n = m.n
    s = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) - 0.5
    e = s @ hz + m.constant
    cls = np.zeros((1 << n, len(ms.class_names)))
    for (i, j, J), c in zip(zz, ms.zzclass):
        x = J * s[:, i] * s[:, j]
        e += x
        cls[:, c] += x
    M = s @ np.asarray(ms.mw) / ms.mnorm
    out = {k: [] for k in ["E", "C", "M"] + ["E" + c for c in ms.class_names]}
    for T in Ts:
        w = np.exp(-(e - e.min()) / T)
        w /= w.sum()
        out["E"].append(w @ e / n)
        out["C"].append((w @ e ** 2 - (w @ e) ** 2) / T ** 2 / n)
        out["M"].append(w @ M)
        for k, c in enumerate(ms.class_names):
            out["E" + c].append(w @ cls[:, k] / ms.cnorm)
    return {k: np.asarray(v) for k, v in out.items()}


def test_qmc_tfim_further_classical_vs_enumeration(qmc_tfim, tmp_path):
    """qmc-tfim with J2, J3a, J3b of both signs, all Delta = 0 (classical), a [111] field and replica exchange on the
    16-site cube: E, C, M and all five bond classes = exact enumeration of the 2^16 states."""
    Ts = np.geomspace(0.4, 3.0, 8)
    J = dict(J2=0.2, J3a=-0.15, J3b=0.1)
    out = str(tmp_path / "c")
    r = subprocess.run([qmc_tfim, f"out={out}", "cluster=pyrochlore:L=1", "Jzz=1", "h=0.4", "dist=delta", "value=0",
                        "T=" + ",".join(f"{t:.10g}" for t in Ts), "pt=1", "sweeps=20000", "therm=2000", "bin=20",
                        "seed=21", "allow_dirty=1", *[f"{k}={v}" for k, v in J.items()]], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    th = tfim.read_thermo(out)
    cl = q.Cluster.named("pyrochlore:L=1")
    m = q.pyrochlore_rtfim(cl, 1.0, 0.4, [1, 1, 1], [0.0] * cl.n, **J)
    ms = q.pyrochlore_rtfim_measure(cl, [1, 1, 1], **J)
    ex = classical_exact(m, ms, th["T"])
    keys = ["E", "C", "M", "Eapex", "Ekag", "EJ2", "EJ3a", "EJ3b"]
    agree({k: (th[k], th["d" + k]) for k in keys}, ex, keys)


TF = ["cluster=pyrochlore:L=1", "Jzz=2.5", "h=5", "dist=halflorentz", "W=3", "cutoff=30", "T=0.2,0.5,1.5",
      "sweeps=400", "therm=50", "bin=10", "allow_dirty=1"]
FILES = ("bins.jsonl", "thermo.csv", "summary.csv", "pt.csv", "frozen.csv", "thermo_fd.csv", "disorder.json")


def tf(exe, out, *extra):
    return subprocess.run([exe, f"out={out}", *TF, *extra], capture_output=True, text=True)


def read(d):
    return {f: open(os.path.join(d, f)).read() for f in FILES}


def test_qmc_tfim_options(qmc_tfim, tmp_path):
    """J2 = J3a = J3b = 0 written out gives the same output as leaving them out, and a run from before the options
    (no keys) resumes with them written as 0; nonzero values add exactly their EJ<x> columns; other lattices refuse
    them."""
    a, b, c, d = (str(tmp_path / x) for x in "abcd")
    assert tf(qmc_tfim, a, "seed=3").returncode == 0
    assert tf(qmc_tfim, b, "seed=3", "J2=0", "J3a=0.0", "J3b=-0").returncode == 0
    assert read(a) == read(b)
    assert tf(qmc_tfim, c, "seed=3", "stop_after=250").returncode == 0
    r = tf(qmc_tfim, c, "seed=3", "resume=1", "J2=0", "J3a=0", "J3b=0")
    assert r.returncode == 0, r.stderr
    assert read(a)["thermo.csv"] == read(c)["thermo.csv"]
    r = tf(qmc_tfim, c + "x", "seed=3", "stop_after=250")
    assert r.returncode == 0 and tf(qmc_tfim, c + "x", "seed=3", "resume=1", "J2=0.1").returncode == 1
    assert tf(qmc_tfim, d, "seed=3", "J2=0.3", "J3b=-0.2").returncode == 0
    head = open(os.path.join(d, "thermo.csv")).readline().strip().split(",")
    assert "EJ2" in head and "EJ3b" in head and "EJ3a" not in head
    assert head.index("EJ2") == head.index("Ekag") + 2 and head.index("EJ3b") == head.index("EJ2") + 2
    r = subprocess.run([qmc_tfim, f"out={tmp_path / 'e'}", "cluster=chain:L=8", "J2=0.1", "T=1", "sweeps=10",
                        "therm=1", "allow_dirty=1"], capture_output=True, text=True)
    assert r.returncode == 1 and "pyrochlore clusters only" in r.stderr
