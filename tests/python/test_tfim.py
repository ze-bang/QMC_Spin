"""SSE for transverse-field Ising models (SseIsing, qmc-tfim).

Every QMC number is compared with an exact one (dense ED, Jordan-Wigner, free spins, ice counting). Estimators of one
run are strongly correlated (E, En, Ex and S^x move together), so the test is applied per observable, over
temperatures that run independently (no replica exchange): chi^2 p >= 0.001 and no |z| > 4.5, a loose threshold
because these tests check many sets at once. Seeds are fixed, so the tests are deterministic."""
import csv
import json
import os
import subprocess

import numpy as np
import pytest
from scipy.stats import chi2

import qmc_suite as q
from qmc_suite import tfim

EIGHT = "pyrochlore:M=1,0,0;0,1,0;0,0,2"


def agree(r, ex, keys):
    for k in keys:
        z = (np.asarray(r[k][0]) - np.asarray(ex[k])) / np.asarray(r[k][1])
        p = chi2.sf(float(np.sum(z ** 2)), len(z))
        assert np.all(np.isfinite(z)) and np.max(np.abs(z)) <= 4.5 and p >= 0.001, (k, np.round(z, 2), p)


def tetrahedron(h=1.3, seed=1):
    d = np.random.default_rng(seed).uniform(0.2, 1.5, 4)
    m = q.Model(4)
    m.add("zz", [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], [1.0] * 6)
    nz = [1, -1 / 3, -1 / 3, -1 / 3]
    m.add("hz", [[i] for i in range(4)], [-h * x for x in nz])
    m.add("hx", [[i] for i in range(4)], [x / 2 for x in d])
    ms = q.IsingMeasure()
    ms.mw, ms.mnorm, ms.group, ms.group_names = nz, 1.0, [0, 1, 2, 3], ["0", "1", "2", "3"]
    ms.zzclass, ms.class_names, ms.cnorm = [0, 0, 0, 1, 1, 1], ["apex", "kag"], 1.0
    return m, ms


ALL = ["E", "En", "M", "dMdT", "Eapex", "Ekag", "Sz0", "Sz1", "Sx0", "Sx1", "Ex0", "Ex1", "Ex"]


@pytest.mark.parametrize("plaq,pairs", [([[0, 1, 2, 3]], True), ([[0, 1, 2, 3]], False), ([], True)])
def test_tetrahedron_vs_ed(plaq, pairs):
    """One tetrahedron, random Delta_i, [111]-type field: every estimator = dense ED, for tetrahedron plaquettes
    with and without the pair rule and for bond plaquettes."""
    m, ms = tetrahedron()
    Ts = [0.1, 0.3, 1.0, 3.0]
    ex = tfim.exact_thermo(m, Ts, ms)
    ex["En"] = ex["E"]
    r = tfim.simulate(m, Ts, 20000, 1000, seed=3, plaquettes=plaq, measure=ms, tet_pairs=pairs, pt=False)
    agree(r, ex, ALL + ["C"])


def test_eight_site_pyrochlore_vs_ed():
    """Smallest disordered case: an 8-site pyrochlore cluster with half-Lorentzian random Delta_i and a [111] field
    (Jzz = 2.5, h = 6, W = 2): E, C, M, dM/dT, apex/kagome bond energies, <S^z>, <S^x> per sublattice = dense ED."""
    cl = q.Cluster.named(EIGHT)
    ds = q.DisorderSpec()
    ds.dist, ds.W, ds.cutoff = "halflorentz", 2.0, 10.0
    m = q.pyrochlore_rtfim(cl, 2.5, 6.0, [1, 1, 1], q.draw_disorder(ds, cl.n, 7, 0))
    ms = q.pyrochlore_rtfim_measure(cl, [1, 1, 1])
    assert m.is_sign_free()
    Ts = [0.2, 0.5, 1.0, 3.0]
    ex = tfim.exact_thermo(m, Ts, ms)
    ex["En"] = ex["E"]
    r = tfim.simulate(m, Ts, 20000, 1000, seed=5, plaquettes=[list(t) for t in cl.tets], measure=ms, pt=False)
    agree(r, ex, ALL + ["C", "Sz2", "Sz3", "Sx2", "Sx3"])


def test_random_open_chain_vs_jordan_wigner():
    """Open chain with random couplings of both signs and random Delta_i, 32 sites: E, C = free fermions."""
    g = np.random.default_rng(2)
    L = 32
    d, J = g.uniform(0.3, 2.0, L), g.uniform(-1.5, 1.5, L - 1)
    Ts = [0.05, 0.2, 1.0]
    E, C = tfim.jw_open_chain(J, d, Ts)
    r = tfim.simulate(tfim.chain_tfim(J, d), Ts, 20000, 1000, seed=1, pt=False)
    agree(r, {"E": E, "En": E, "C": C}, ["E", "En", "C"])


def test_free_spins():
    """J = h = 0 on the 16-site pyrochlore: two-level Schottky of each Delta_i (half-Lorentzian, W = 1)."""
    cl = q.Cluster.named("pyrochlore:L=1")
    ds = q.DisorderSpec()
    ds.dist, ds.W, ds.cutoff = "halflorentz", 1.0, 20.0
    delta = q.draw_disorder(ds, cl.n, 3, 1)
    m = q.pyrochlore_rtfim(cl, 0.0, 0.0, [1, 1, 1], delta)
    Ts = [0.05, 0.3, 2.0]
    E, C, X = tfim.free_spins(delta, Ts)
    ms = q.IsingMeasure()                                # one group: <S^x> averaged over all sites
    r = tfim.simulate(m, Ts, 20000, 500, seed=2, measure=ms, pt=False)
    agree(r, {"E": E, "En": E, "C": C, "Sxall": X}, ["E", "En", "C", "Sxall"])


@pytest.mark.parametrize("h,M,E", [(1.5, 2 / 3, -0.25 - 1.5 / 6), (4.5, 1.0, -4.5 / 4)])
def test_ising_spin_ice_plateau_and_saturation(h, M, E):
    """Delta = 0: nearest-neighbour spin ice (Jzz = 1) in a [111] field. Annealed by replica exchange to T = 0.05:
    kagome-ice plateau M = 2/3, E = -Jzz/4 - h/6 per site for 0 < h < 3 Jzz; saturation M = 1, E = -h/4 above."""
    cl = q.Cluster.named("pyrochlore:L=1")
    m = q.pyrochlore_rtfim(cl, 1.0, h, [1, 1, 1], [0.0] * cl.n)
    ms = q.pyrochlore_rtfim_measure(cl, [1, 1, 1])
    Ts = np.geomspace(0.05, 3.0, 16)
    r = tfim.simulate(m, Ts, 3000, 1000, seed=4, plaquettes=[list(t) for t in cl.tets], measure=ms)
    assert abs(r["M"][0][0] - M) < 1e-3 and abs(r["E"][0][0] - E) < 1e-3, (r["M"][0][0], r["E"][0][0])


def test_kagome_ice_count():
    """Exact kagome-ice count (perfect matchings) = brute force over the 12 kagome spins of pyrochlore:L=1."""
    cl = q.Cluster.named("pyrochlore:L=1")
    kag = [i for i in range(cl.n) if cl.sub[i] != 0]
    pos = {s: k for k, s in enumerate(kag)}
    tk = [[pos[x] for x in t if cl.sub[x] != 0] for t in cl.tets]
    brute = sum(all(sum(c >> k & 1 for k in t) == 1 for t in tk) for c in range(1 << len(kag)))
    assert tfim.kagome_ice_states(cl) == brute > 0


def test_exact_trace_equals_dense_ed():
    """The complete-basis Lanczos trace (the 16-site reference) = dense ED on 8 sites, to 1e-10."""
    cl = q.Cluster.named(EIGHT)
    ds = q.DisorderSpec()
    ds.dist, ds.W, ds.cutoff = "halflorentz", 2.0, 10.0
    m = q.pyrochlore_rtfim(cl, 2.5, 6.0, [1, 1, 1], q.draw_disorder(ds, cl.n, 7, 0))
    ms = q.pyrochlore_rtfim_measure(cl, [1, 1, 1])
    Ts = [0.1, 0.5, 3.0]
    ex, tr = tfim.exact_thermo(m, Ts, ms), tfim.exact_trace_thermo(m, Ts, ms, krylov=60, block=64)
    for k in ["E", "C", "M", "dMdT", "Eapex", "Ekag", "Sz0", "Sz1"]:
        assert np.max(np.abs(ex[k] - tr[k])) < 1e-10, k


def test_disorder_and_gauge():
    ds = q.DisorderSpec()
    ds.dist, ds.W, ds.cutoff = "halflorentz", 2.0, 30.0
    a = np.array(q.draw_disorder(ds, 200000, 5, 0))
    assert a.min() >= 0 and a.max() <= 30 and np.array_equal(a[:10], q.draw_disorder(ds, 10, 5, 0))
    assert not np.array_equal(a[:10], q.draw_disorder(ds, 10, 5, 1))
    mean = tfim.halflorentz_average(lambda x: x, 2.0, 30.0)
    assert abs(a.mean() - mean) < 4 * a.std() / np.sqrt(len(a))
    ds.dist, ds.mean, ds.sigma = "gauss", 0.2, 1.0
    cl = q.Cluster.named("pyrochlore:L=1")
    d = q.draw_disorder(ds, cl.n, 1, 0)
    assert min(d) < 0
    m = q.pyrochlore_rtfim(cl, 1.0, 0.5, [1, 1, 1], d)
    assert m.is_sign_free() and list(m.gauge) == [(-1 if x < 0 else 1) for x in d]
    hop = q.pyrochlore_xxz(cl, 1.0, 0.05)
    with pytest.raises(ValueError, match="zz, hz and hx terms only"):
        q.IsingTables(hop)


def test_local_axes():
    z = np.array([q.pyrochlore_local_z(b) for b in range(4)])
    n = np.ones(3) / np.sqrt(3)
    assert np.allclose(z @ n, [1, -1 / 3, -1 / 3, -1 / 3]) and np.allclose(np.linalg.norm(z, axis=1), 1)
    cl = q.Cluster.named("pyrochlore:L=1")
    t = cl.tets[0]                                        # the up tetrahedron of cell 0: z_b points into its centre
    c = np.mean([cl.pos[x] for x in t], 0)
    for x in t:
        dv = c - np.asarray(cl.pos[x])
        assert abs(dv @ z[cl.sub[x]] / np.linalg.norm(dv) - 1) < 1e-9


TF = ["cluster=pyrochlore:L=1", "Jzz=2.5", "h=5", "dist=halflorentz", "W=3", "cutoff=30", "T=0.2,0.5,1.5",
      "sweeps=400", "therm=50", "bin=10", "allow_dirty=1"]


def tf(exe, out, *extra):
    return subprocess.run([exe, f"out={out}", *TF, *extra], capture_output=True, text=True)


def read(d):
    return "".join(open(os.path.join(d, f)).read() for f in ("bins.jsonl", "thermo.csv", "summary.csv", "pt.csv",
                                                             "frozen.csv"))


def test_qmc_tfim_determinism_resume_provenance(qmc_tfim, tmp_path):
    a, b, c = (str(tmp_path / x) for x in "abc")
    assert tf(qmc_tfim, a, "seed=3").returncode == 0
    assert tf(qmc_tfim, b, "seed=3", "threads=3").returncode == 0          # any thread count: bit-identical
    assert read(a) == read(b)
    r = tf(qmc_tfim, c, "seed=3", "stop_after=250")
    assert r.returncode == 0 and not os.path.exists(os.path.join(c, "thermo.csv"))
    assert tf(qmc_tfim, c, "seed=3", "resume=1").returncode == 0
    assert read(a) == read(c)
    r = tf(qmc_tfim, a, "seed=3")
    assert r.returncode == 1 and "refusing to overwrite" in r.stderr
    r = tf(qmc_tfim, c, "seed=4", "resume=1")
    assert r.returncode == 1 and "differ from the checkpoint" in r.stderr
    man = json.load(open(os.path.join(a, "manifest.json")))
    assert man["build"]["commit"] == q.build_info()["commit"] and man["status"] == "complete"
    ds = q.DisorderSpec()
    ds.dist, ds.W, ds.cutoff = "halflorentz", 3.0, 30.0
    assert json.load(open(os.path.join(a, "disorder.json")))["delta"] == q.draw_disorder(ds, 16, 1, 0)
    th = tfim.read_thermo(a)
    assert np.allclose(th["T"], [0.2, 0.5, 1.5]) and np.all(th["dE"] > 0)
    assert subprocess.run([qmc_tfim, "--version"], capture_output=True, text=True).stdout.startswith("# build: qmc-tfim")


def test_qmc_tfim_anneal_determinism_resume(qmc_tfim, tmp_path):
    """Cooling (anneal=1: every temperature starts from the thermalized state of the next higher one) with the Delta_i
    of a file: the same bytes for a rerun, for any thread count and after stop and resume, and other numbers than
    without cooling."""
    df = tmp_path / "delta.txt"
    df.write_text("\n".join(map(str, np.linspace(0.1, 4.6, 16))) + "\n")
    args = ["seed=3", "pt=0", f"delta_file={df}"]
    a, b, c, d, e = (str(tmp_path / x) for x in "abcde")
    for out, threads in ((a, 1), (b, 1), (c, 3)):
        r = tf(qmc_tfim, out, *args, "anneal=1", f"threads={threads}")
        assert r.returncode == 0, r.stderr
    assert read(a) == read(b) == read(c)
    r = tf(qmc_tfim, d, *args, "anneal=1", "stop_after=250")
    assert r.returncode == 0 and not os.path.exists(os.path.join(d, "thermo.csv")), r.stderr
    r = tf(qmc_tfim, d, *args, "anneal=1", "resume=1")
    assert r.returncode == 0, r.stderr
    assert read(a) == read(d)
    assert tf(qmc_tfim, e, *args, "anneal=0").returncode == 0 and read(a) != read(e)


def test_qmc_tfim_anneal_vs_exact(qmc_tfim, tmp_path):
    """A cooled run with the Delta_i of a file on the 8-site pyrochlore cluster of test_eight_site_pyrochlore_vs_ed:
    E, C, M, dM/dT, apex/kagome bond energies and <S^z> of thermo.csv = dense ED."""
    cl = q.Cluster.named(EIGHT)
    ds = q.DisorderSpec()
    ds.dist, ds.W, ds.cutoff = "halflorentz", 2.0, 10.0
    delta = q.draw_disorder(ds, cl.n, 7, 0)
    df, out = tmp_path / "delta.txt", str(tmp_path / "run")
    df.write_text("\n".join(map(str, delta)) + "\n")
    r = subprocess.run([qmc_tfim, f"out={out}", f"cluster={EIGHT}", "Jzz=2.5", "h=6", f"delta_file={df}",
                        "T=0.2,0.5,1,3", "anneal=1", "pt=0", "sweeps=20000", "therm=1000", "bin=50", "seed=5",
                        "allow_dirty=1"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    th = tfim.read_thermo(out)
    ex = tfim.exact_thermo(q.pyrochlore_rtfim(cl, 2.5, 6.0, [1, 1, 1], delta), th["T"],
                           q.pyrochlore_rtfim_measure(cl, [1, 1, 1]))
    keys = ["E", "C", "M", "dMdT", "Eapex", "Ekag", "Sz0", "Sz1"]
    agree({k: (th[k], th["d" + k]) for k in keys}, ex, keys)


def test_disorder_average(qmc_tfim, tmp_path):
    runs = []
    for k in range(3):
        d = str(tmp_path / f"r{k}")
        assert tf(qmc_tfim, d, f"realization={k}", f"seed={k + 1}").returncode == 0
        runs.append(d)
    avg = tfim.disorder_average(runs)
    assert avg["n_realizations"] == 3 and "realizations<20" in avg["flags"]
    x = np.array([tfim.read_thermo(r)["M"] for r in runs])
    assert np.allclose(avg["M"], x.mean(0)) and np.allclose(avg["M_scatter"], x.std(0, ddof=1) / np.sqrt(3))
    bad = str(tmp_path / "bad")
    assert tf(qmc_tfim, bad, "realization=9", "h=5.5").returncode == 0
    with pytest.raises(ValueError, match="more than the realization"):
        tfim.disorder_average(runs + [bad])


def test_cli_tfim_average(qmc_tfim, tmp_path, capsys):
    from qmc_suite import cli
    runs = []
    for k in range(2):
        d = str(tmp_path / f"r{k}")
        assert tf(qmc_tfim, d, f"realization={k}").returncode == 0
        runs.append(d)
    assert cli.main(["tfim-average", *runs, "--csv", str(tmp_path / "avg.csv")]) == 0
    head = open(tmp_path / "avg.csv").readline().strip().split(",")
    assert head[:4] == ["T", "n", "n_scatter", "n_within"] and "M_scatter" in head and "dMdT_within" in head
    assert cli.main(["tfim-average", runs[0], runs[0]]) == 1


def test_frozen_site_diagnostic(qmc_tfim, tmp_path):
    """A site that never had a flip operator and never changed state in the measurement is reported frozen (seen at
    1024 sites and 0.05 K: one site with Delta = 2.4e-4 K sat in opposite states in different seeds for all 2e4
    sweeps while the in-run errors were 30x smaller). Free spins: none. Delta = 0 at saturation: every site,
    in the exact saturated state. One Delta = 0 site among Delta = 3 sites in a strong field: that site only."""
    base = ["cluster=pyrochlore:L=1", "bin=10", "seed=3", "pt=0", "allow_dirty=1"]
    a = str(tmp_path / "free")
    assert subprocess.run([qmc_tfim, f"out={a}", *base, "Jzz=0", "h=0", "dist=halflorentz", "W=5", "cutoff=50",
                           "T=0.05,0.5", "sweeps=2000", "therm=200"], capture_output=True).returncode == 0
    th = tfim.read_thermo(a)
    assert list(th["frozen_sites"]) == [0, 0] and th["frozen"] == [] and not any("frozen" in f for f in th["flags"])
    b = str(tmp_path / "sat")
    assert subprocess.run([qmc_tfim, f"out={b}", *base, "Jzz=1", "h=4.5", "dist=delta", "value=0", "T=0.05",
                           "sweeps=2000", "therm=200"], capture_output=True).returncode == 0
    th = tfim.read_thermo(b)
    sub = q.Cluster.named("pyrochlore:L=1").sub
    assert th["frozen_sites"][0] == 16 and "frozen:16" in th["flags"][0]
    assert sorted(f["site"] for f in th["frozen"]) == list(range(16))
    assert all(f["Sz"] == (0.5 if sub[f["site"]] == 0 else -0.5) for f in th["frozen"])   # saturated: n.z_i S^z_i > 0
    d = [3.0] * 16
    d[5] = 0.0
    df = tmp_path / "delta.txt"
    df.write_text("\n".join(map(str, d)) + "\n")
    c = str(tmp_path / "one")
    assert subprocess.run([qmc_tfim, f"out={c}", *base, "Jzz=2.5", "h=12", f"delta_file={df}", "T=0.2,5",
                           "sweeps=400", "therm=50"], capture_output=True).returncode == 0
    th = tfim.read_thermo(c)
    assert list(th["frozen_sites"]) == [1, 0] and [(f["site"], f["Delta"], f["Sz"]) for f in th["frozen"]] == [(5, 0.0, -0.5)]


def test_qmc_tfim_thermo_uses_every_bin(qmc_tfim, tmp_path):
    """Regression: C and dMdT in thermo.csv and summary.csv once came from the first 32 * floor(nb / 32) bins only (TF: 400 sweeps / bin 10 = 40 bins, 8 dropped).
    Every bin must enter: both columns and their errors equal analysis.block_jackknife over all bins of bins.jsonl."""
    from qmc_suite.analysis import block_jackknife
    a, N = str(tmp_path / "a"), 16
    assert tf(qmc_tfim, a, "seed=3").returncode == 0
    rows = [json.loads(l) for l in open(os.path.join(a, "bins.jsonl"))]
    th = tfim.read_thermo(a)
    summ = {(int(r["slot"]), r["observable"]): r for r in csv.DictReader(open(os.path.join(a, "summary.csv")))}
    for k, T in enumerate(th["T"]):
        B = np.array([[x[f"{n}@{k}"] for n in ("n", "n2", "M", "Mn")] for x in rows if f"n@{k}" in x])
        assert len(B) == 40
        fC = lambda m: (m[1] - m[0] ** 2 - m[0]) / N
        fD = lambda m: -(m[3] - m[2] * m[0]) / T
        for nm, f, scale in (("C", fC, B[:, 1].mean() / N), ("dMdT", fD, abs(B[:, 3].mean()) / T)):
            v, e = block_jackknife(B, f)
            assert abs(th[nm][k] - v) < 1e-12 * scale, (nm, T, th[nm][k], v)
            assert abs(th["d" + nm][k] - e) < 1e-6 * e, (nm, T, th["d" + nm][k], e)
            assert float(summ[(k, nm)]["mean"]) == th[nm][k] and float(summ[(k, nm)]["error"]) == th["d" + nm][k]
            assert abs(f(B[:32].mean(0)) - v) > 1e-6 * scale, (nm, T)       # the case bites
