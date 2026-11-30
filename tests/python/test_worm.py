"""Continuous-time worm (Worm, qmc-worm): every estimator against dense ED and Jordan-Wigner on small systems (field
nodes alone, hops alone, both, a gauge, inhomogeneous couplings), the structural self-test with hexagon moves and
field nodes, known pitfalls (G estimator factor 2, frozen ordered start, append on rerun), the qmc-worm run folder
(determinism, threads, resume in all three drivers) and replica exchange (qmc-worm and qmc-sse) against ED.

Pass rule for QMC vs exact (as test_sse_xxz.py): per observable over its temperatures chi^2
p >= 0.001 and no |z| > 4.5, with in-run jackknife errors over long bins. Seeds are fixed, so the tests are
deterministic."""
import json
import os
import subprocess

import numpy as np
import pytest
from scipy.stats import chi2

import qmc_suite as q
from qmc_suite import exact, tfim, worm


def agree(r, ex, keys, zmax=4.5, pmin=1e-3):
    for k in keys:
        z = np.ravel((np.asarray(r[k][0]) - np.asarray(ex[k])) / np.asarray(r[k][1]))
        p = chi2.sf(float(np.sum(z ** 2)), len(z))
        assert np.all(np.isfinite(z)) and np.max(np.abs(z)) <= zmax and p >= pmin, (k, np.round(z, 2), p)


def group_refs(ex, names):
    for a in range(len(names)):
        for b in range(a, len(names)):
            ex[f"G{names[a]}_{names[b]}"] = 0.5 * (ex["G"][:, a, b] + ex["G"][:, b, a])
    return ex


def ring(n, J, t, h=None, lam=None):
    m = q.Model(n)
    b = [[i, (i + 1) % n] for i in range(n)]
    m.add("zz", b, list(np.broadcast_to(J, n)))
    if t is not None:
        m.add("hop", b, list(np.broadcast_to(t, n)))
    if h is not None:
        m.add("hz", [[i] for i in range(n)], list(np.broadcast_to(h, n)))
    if lam is not None:
        m.add("hx", [[i] for i in range(n)], list(np.broadcast_to(lam, n)))
    return m


def two_groups(n):
    s = q.worm_spec_plain(n)
    s.group = [i % 2 for i in range(n)]
    s.group_names = ["a", "b"]
    return s


# ------------------------------------------------------------------------------------------- estimators vs ED
def test_worm_vs_ed_all_terms():
    """zz, hop, hz and hx together, every amplitude different: E, C, X and the group-pair G (field nodes and kinks)."""
    m = ring(4, [1.0, 0.7, 1.0, 0.4], [0.5, 0.3, 0.6, 0.5], [0.2, -0.1, 0.0, 0.3], [0.3, 0.2, 0.25, 0.3])
    Ts = [0.3, 1.0]
    sp = two_groups(4)
    r = worm.simulate(m, sp, Ts, sweeps=20000, therm=2000, steps=200, seed=11, check_every=2000)
    ex = group_refs(exact.thermo(m, Ts, groups=sp.group), ["a", "b"])
    ex["X"] = exact.transverse_x(m, Ts)
    agree(r, ex, ["E", "C", "X", "Ga_a", "Ga_b", "Gb_b"])


def test_worm_vs_ed_tetrahedron_lam0():
    """No field: the plain worm on a frustrated tetrahedron (zz on all 6 bonds) with a longitudinal field."""
    b = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]
    m = q.Model(4)
    m.add("zz", b, [1.0] * 6)
    m.add("hop", b, [0.3] * 6)
    m.add("hz", [[i] for i in range(4)], [0.1] * 4)
    Ts = [0.15, 0.5]
    sp = q.worm_spec_plain(4)
    sp.group = [0, 1, 2, 3]
    sp.group_names = ["0", "1", "2", "3"]
    sp.pyrochlore = True
    r = worm.simulate(m, sp, Ts, sweeps=20000, therm=2000, steps=200, seed=12)
    ex = exact.thermo(m, Ts, groups=sp.group)
    G = ex["G"]
    ex["Gs"] = np.array([np.trace(g) / 4 for g in G])
    ex["Gc"] = np.array([(g.sum() - np.trace(g)) / 12 for g in G])
    ex["X"] = np.zeros(len(Ts))
    agree(r, ex, ["E", "C", "Gs", "Gc"])
    assert np.all(r["X"][0] == 0) and np.all(r["k"][0] > 0)


def test_worm_gauge_antiferromagnet():
    """Heisenberg antiferromagnet on a 6-ring: hop amplitude -1/2 becomes sign-free under the sublattice gauge, and the
    measured G between sublattices carries the gauge sign (negative)."""
    cl = q.Cluster.named("chain:L=6")
    m = q.xxz(cl, 1, 1.0, 1.0)
    assert not m.is_sign_free() and q.find_gauge(m)
    Ts = [0.3, 1.0]
    sp = two_groups(6)
    r = worm.simulate(m, sp, Ts, sweeps=20000, therm=2000, steps=300, seed=13)
    ex = group_refs(exact.thermo(m, Ts, groups=sp.group), ["a", "b"])
    agree(r, ex, ["E", "C", "Ga_a", "Ga_b", "Gb_b"])
    assert np.all(r["Ga_b"][0] < 0)


def test_worm_tfim_open_chain_vs_jordan_wigner():
    """Field nodes alone (no hops): the open transverse-field Ising chain against Jordan-Wigner (E, C, <X>)."""
    n, J, D = 8, 1.0, 0.8
    m = q.Model(n)
    m.add("zz", [[i, i + 1] for i in range(n - 1)], [J] * (n - 1))
    m.add("hx", [[i] for i in range(n)], [D / 2] * n)            # -lam (S+ + S-) = -Delta S^x
    Ts = [0.2, 0.5, 1.0]
    r = worm.simulate(m, q.worm_spec_plain(n), Ts, sweeps=20000, therm=2000, steps=200, seed=14, check_every=5000)
    E, C = tfim.jw_open_chain(J, [D] * n, Ts)
    X = tfim.jw_open_chain_x(J, [D] * n, Ts)
    agree(r, {"E": E, "C": C, "X": X}, ["E", "C", "X"])
    assert np.all(r["k"][0] > 0)


def test_worm_xx_ring_hops_only():
    """Hops alone (no S^z S^z): the XX ring against ED (free fermions with parity sectors)."""
    cl = q.Cluster.named("chain:L=6")
    m = q.xxz(cl, 1, 0.0, -1.0)                                   # ferromagnetic XY: t = +1/2, sign-free
    Ts = [0.2, 0.6]
    r = worm.simulate(m, q.worm_spec_plain(6), Ts, sweeps=20000, therm=2000, steps=200, seed=15)
    ex = exact.thermo(m, Ts)
    ex["Gall_all"] = ex["G"][:, 0, 0]
    agree(r, ex, ["E", "C", "Gall_all"])
    E, C = exact.xx_chain(6, Ts, -1.0)
    assert np.allclose(E, ex["E"]) and np.allclose(C, ex["C"])


def test_trap_g_factor_two():
    """Known pitfall: head and tail of the worm are labelled ends, so each physical configuration is sampled twice
    and G = P(G)/P(Z) / (2 eta beta). The estimator must equal ED's G_ij on a dimer and
    must be far from twice it (the pre-fix value)."""
    m = q.Model(2)
    m.add("zz", [[0, 1]], [0.5])
    m.add("hop", [[0, 1]], [1.0])
    sp = q.worm_spec_plain(2)
    sp.group = [0, 1]
    sp.group_names = ["a", "b"]
    Ts = [0.5]
    r = worm.simulate(m, sp, Ts, sweeps=20000, therm=2000, steps=100, seed=16)
    ex = group_refs(exact.thermo(m, Ts, groups=sp.group), ["a", "b"])
    agree(r, ex, ["Ga_a", "Ga_b", "Gb_b"])
    g, dg = r["Ga_b"][0][0], r["Ga_b"][1][0]
    assert abs(g - 2 * ex["Ga_b"][0]) > 20 * dg and abs(g - ex["Ga_b"][0]) < 4.5 * dg


# ------------------------------------------------------------------------------------- self-test and hexagons
def test_worm_check_with_hexagons_and_field_nodes():
    """Structural self-test (Worm::check: structure, kink count, action from scratch, field lists) every 20
    sweeps with hexagon moves and field nodes together, at L = 2; the hexagon moves must be accepted sometimes."""
    cl = q.Cluster.named("pyrochlore:L=2")
    m = q.pyrochlore_xxz(cl, 1.0, 0.06, 0.0, 0.005)
    sp = q.worm_spec(cl, True)
    assert sp.n_hexes == 128 and sp.hex_rejected == 0              # L = 2: 128 usable hexagons, 0 rejected
    r = q.Rng(5, 0)
    ice = q.IceSampler(cl)
    ice.set_ordered()
    ice.sample(r, 100)
    out = worm.simulate(m, sp, [0.012], sweeps=200, therm=200, steps=2000, seed=19, hex_rate=0.3,
                        init=[int(s > 0) for s in ice.spins], check_every=20)    # raises if a check fails
    att, acc, hatt, hacc, hblk = out["stats"][0]
    assert min(hacc) > 0 and acc[6] > 0 and acc[7] > 0 and out["X"][0][0] > 0, (hatt, hacc, hblk, acc)


def test_hexagon_moves_unbiased_at_l2():
    """Hexagon moves leave the distribution unchanged: worm + hexagons vs the plain worm at L = 2, J+- = 0.06, T = 0.05
    (both equilibrate there), E and Gs."""
    cl = q.Cluster.named("pyrochlore:L=2")
    m = q.pyrochlore_xxz(cl, 1.0, 0.06)
    sp = q.worm_spec(cl, True)
    tab = q.WormTables(m, sp)
    a = worm.simulate(m, sp, [0.05], sweeps=2000, therm=300, steps=2000, seed=17, hex_rate=0.3, tables=tab)
    b = worm.simulate(m, sp, [0.05], sweeps=2000, therm=300, steps=2000, seed=18, tables=tab)
    for k in ("E", "Gs", "Gc"):
        z = (a[k][0][0] - b[k][0][0]) / np.hypot(a[k][1][0], b[k][1][0])
        assert abs(z) < 4.5, (k, z)
    assert a["stats"][0][3][0] > 0                                  # insertions accepted


def test_worm_refusals():
    cl = q.Cluster.named("chain:L=4")
    m = q.Model(4)
    m.add("hop", [[0, 1]], [-0.5])                                  # positive off-diagonal, no gauge set
    with pytest.raises(ValueError, match="sign problem"):
        q.WormTables(m, q.worm_spec_plain(4))
    m = q.Model(4)
    m.add("hx", [[0]], [-0.1])
    with pytest.raises(ValueError, match="sign problem"):
        q.WormTables(m, q.worm_spec_plain(4))
    m = q.Model(4)
    m.add("loop", [[0, 1, 2, 3]], [0.1])
    with pytest.raises(ValueError, match="not supported"):
        q.WormTables(m, q.worm_spec_plain(4))
    del cl


# --------------------------------------------------------------------------------------------- qmc-worm runs
def run(exe, out, *args):
    return subprocess.run([exe, f"out={out}", "allow_dirty=1", *args], capture_output=True, text=True)


def thermo(d):
    lines = open(os.path.join(d, "thermo.csv")).read().strip().split("\n")
    head = lines[0].split(",")
    rows = [l.split(",") for l in lines[1:]]
    return {h: np.array([float(r[i]) if r[i] not in ("", "null") else np.nan for r in rows]) for i, h in enumerate(head[:-1])} | {
        "flags": [r[-1] for r in rows]}


def files(d, names=("bins.jsonl", "summary.csv", "thermo.csv", "pt.csv")):
    return {f: open(os.path.join(d, f)).read() for f in names if os.path.exists(os.path.join(d, f))}


SMALL = ["model=pyrochlore", "cluster=pyrochlore:L=1", "Jpm=0.05", "lam=0.02", "T=0.05,0.08,0.12", "steps=500",
         "therm=40", "sweeps=200", "bin=10", "seed=7"]


@pytest.mark.parametrize("mode", [[], ["anneal=1"], ["pt=1", "pt_feedback=2"]])
def test_worm_run_folder_determinism(qmc_worm, tmp_path, mode):
    """Bit-identical rerun, thread count and stop/resume, for the independent, anneal and replica-exchange drivers."""
    a, b, c = (str(tmp_path / x) for x in "abc")
    assert run(qmc_worm, a, *SMALL, *mode, "threads=1").returncode == 0
    assert run(qmc_worm, b, *SMALL, *mode, "threads=3").returncode == 0
    assert files(a) == files(b)
    stop = "stop_after=" + ("170" if "anneal=1" in mode else "70")
    r = run(qmc_worm, c, *SMALL, *mode, stop)
    assert r.returncode == 0 and not os.path.exists(os.path.join(c, "thermo.csv")), r.stderr
    r = run(qmc_worm, c, *SMALL, *mode, "resume=1")
    assert r.returncode == 0, r.stderr
    assert files(a) == files(c)
    m = json.load(open(os.path.join(a, "manifest.json")))
    assert m["status"] == "complete" and m["mode"] == {(): "independent", ("anneal=1",): "anneal"}.get(tuple(mode), "pt")


def test_trap_append_on_rerun_worm(qmc_worm, tmp_path):
    """Known pitfall: a rerun into an existing output appends and duplicates rows. qmc-worm refuses instead."""
    a = str(tmp_path / "a")
    assert run(qmc_worm, a, *SMALL).returncode == 0
    r = run(qmc_worm, a, *SMALL)
    assert r.returncode == 1 and "refusing to overwrite" in r.stderr


def test_trap_init_uniform(qmc_worm, tmp_path):
    """Known pitfall: the ordered ice state (sublattices 0, 1 up) has no flippable hexagon and freezes at L = 3. The default
    start is a random ice state; the ordered state must be asked for and is flagged in every row."""
    args = ["cluster=pyrochlore:L=2", "Jpm=0.05", "T=0.1", "steps=500", "therm=10", "sweeps=40", "bin=10"]
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    assert run(qmc_worm, a, *args).returncode == 0
    assert run(qmc_worm, b, *args, "init=ordered").returncode == 0
    sa = json.load(open(os.path.join(a, "manifest.json")))
    sb = json.load(open(os.path.join(b, "manifest.json")))
    assert sa["init"] == "ice" and sa["start"]["ice"] and sa["start"]["flippable_hexagons"] > 0 and abs(sa["start"]["overlap_with_ordered"]) < 0.9
    assert sb["init"] == "ordered" and sb["start"]["flippable_hexagons"] == 0 and sb["start"]["overlap_with_ordered"] == 1
    assert all("ordered-start" in f for f in thermo(b)["flags"]) and not any("ordered-start" in f for f in thermo(a)["flags"])


def _worm_csv(d):
    lines = open(os.path.join(d, "worm.csv")).read().strip().split("\n")
    head = lines[0].split(",")
    return [dict(zip(head, l.split(","))) for l in lines[1:]]


@pytest.mark.parametrize("mode", [[], ["anneal=1"]])
def test_worm_thermo_uses_every_bin(qmc_worm, tmp_path, mode):
    """Regression: thermo.csv once took its values and errors from the first 32 * floor(nb / 32) bins only (40 bins
    per T: 8 dropped, errors^2 1.25x larger than needed). Every bin must enter: E and Gs of thermo.csv equal the all-bin ratios of bins.jsonl."""
    a = str(tmp_path / "a")
    args = ["cluster=pyrochlore:L=1", "Jpm=0.05", "T=0.08,0.2", "steps=300", "therm=20", "sweeps=400", "bin=10", "seed=5"]
    r = run(qmc_worm, a, *args, *mode)
    assert r.returncode == 0, r.stderr
    rows = [json.loads(l) for l in open(os.path.join(a, "bins.jsonl"))]
    t = thermo(a)
    for k, T in enumerate(t["T"]):
        col = lambda n: np.array([x[f"{n}@{k}"] for x in rows if f"{n}@{k}" in x])
        Z = col("Z")
        assert len(Z) == 40
        E = col("eZ").sum() / Z.sum()
        gs = sum((col(f"gZ{x}_{x}") * 2).sum() for x in range(4)) / Z.sum() / 4
        assert abs(t["E"][k] - E) < 1e-12 * abs(E), (T, t["E"][k], E)
        assert abs(t["Gs"][k] - gs) < 1e-12 * abs(gs), (T, t["Gs"][k], gs)
        assert t["dE"][k] > 0


def test_anneal_worm_csv_per_temperature(qmc_worm, tmp_path):
    """Regression (a07e8b3): with anneal=1, every worm.csv row showed the coldest temperature's move counters. Each row
    now holds that temperature's counters, and they survive stop/resume."""
    a, c = str(tmp_path / "a"), str(tmp_path / "c")
    args = ["cluster=pyrochlore:L=2", "Jpm=0.05", "T=0.02,0.5", "steps=300", "therm=20", "sweeps=60", "bin=10", "seed=5",
            "hex=0.3", "anneal=1"]
    assert run(qmc_worm, a, *args).returncode == 0
    w = {float(x["T"]): x for x in _worm_csv(a)}
    hot, cold = w[0.5], w[0.02]
    assert all(hot[k] != cold[k] for k in ("acc_jump", "acc_unjump", "hex_insert_att"))
    assert int(hot["hex_insert_att"]) > 0 and int(cold["hex_insert_att"]) > 0
    assert run(qmc_worm, c, *args, "stop_after=50").returncode == 0     # stops inside the first (hot) temperature
    assert run(qmc_worm, c, *args, "resume=1").returncode == 0
    assert open(os.path.join(a, "worm.csv")).read().split("\n")[1].split(",")[:-1] == \
        open(os.path.join(c, "worm.csv")).read().split("\n")[1].split(",")[:-1]


def test_worm_program_vs_ed_and_options(qmc_worm, tmp_path):
    """qmc-worm on an open TFIM chain (bc=open, model=xxz with Jxy = 0 and lam) against Jordan-Wigner, and the
    check= self-test option."""
    n, D = 8, 0.8
    Ts = [0.3, 0.6]
    a = str(tmp_path / "a")
    r = run(qmc_worm, a, "model=xxz", f"cluster=chain:L={n}", "bc=open", "Jz=1", "Jxy=0", f"lam={D / 2}",
            "T=" + ",".join(map(str, Ts)), "steps=400", "therm=500", "sweeps=20000", "bin=100", "seed=3", "check=2000")
    assert r.returncode == 0, r.stderr
    t = thermo(a)
    E, C = tfim.jw_open_chain(1.0, [D] * n, Ts)
    X = tfim.jw_open_chain_x(1.0, [D] * n, Ts)
    agree({"E": (t["E"], t["dE"]), "C": (t["C"], t["dC"]), "X": (t["X"], t["dX"])}, {"E": E, "C": C, "X": X}, ["E", "C", "X"])


def test_pt_worm_vs_ed(qmc_worm, tmp_path):
    """Replica exchange over the worm (Z-sector swaps; field nodes count as events) against ED: 6-ring XXZ with a
    longitudinal and a transverse field, 5 temperatures. Swaps must be accepted and round trips happen."""
    cl = q.Cluster.named("chain:L=6")
    Ts = [0.25, 0.33, 0.45, 0.6, 0.8]
    a = str(tmp_path / "a")
    r = run(qmc_worm, a, "model=xxz", "cluster=chain:L=6", "Jz=1", "Jxy=-1", "h=0.2", "lam=0.15",
            "T=" + ",".join(map(str, Ts)), "steps=200", "therm=1000", "sweeps=40000", "bin=200", "seed=4", "pt=1")
    assert r.returncode == 0, r.stderr
    t = thermo(a)
    m = q.xxz(cl, 1, 1.0, -1.0, 0.2)
    m.add("hx", [[i] for i in range(6)], [0.15] * 6)
    ex = exact.thermo(m, Ts)
    ex["X"] = exact.transverse_x(m, Ts)
    agree({k: (t[k], t["d" + k]) for k in ("E", "C", "X")}, ex, ["E", "C", "X"])
    pt = open(os.path.join(a, "pt.csv")).read()
    rows = [l.split(",") for l in pt.strip().split("\n")[1:] if not l.startswith("#")]
    assert all(int(x[4]) > 0 for x in rows[:-1])
    assert int(pt.split("round_trips ")[1].split()[0]) > 10


def test_pt_sse_vs_ed(qmc_sse, tmp_path):
    """Replica exchange over the directed-loop SSE (qmc-sse pt=1, with ladder feedback) against ED on an 8-site
    Heisenberg ring; the ladder keeps its end points and stays ascending."""
    a = str(tmp_path / "a")
    Treq = [0.2, 0.3, 0.45, 0.7, 1.0]
    r = subprocess.run([qmc_sse, f"out={a}", "allow_dirty=1", "model=xxz", "cluster=chain:L=8", "Jz=1", "Jxy=1",
                        "T=" + ",".join(map(str, Treq)), "sweeps=30000", "therm=3000", "bin=100", "seed=6", "pt=1",
                        "pt_feedback=3"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    man = json.load(open(os.path.join(a, "manifest.json")))
    Ts = man["pt"]["temperatures"]
    assert Ts[0] == Treq[0] and Ts[-1] == Treq[-1] and np.all(np.diff(Ts) > 0) and man["pt"]["round_trips"] > 10
    lines = open(os.path.join(a, "thermo.csv")).read().strip().split("\n")
    head = lines[0].split(",")
    rows = np.array([[float(x) for x in l.split(",")[:-1]] for l in lines[1:]])
    col = {h: rows[:, i] for i, h in enumerate(head[:-1])}
    assert np.allclose(col["T"], Ts)
    cl = q.Cluster.named("chain:L=8")
    ex = exact.thermo(q.xxz(cl, 1, 1.0, 1.0), Ts)
    agree({"E": (col["E"], col["dE"]), "C": (col["C"], col["dC"])}, ex, ["E", "C"])


def test_pt_sse_swap_rate_is_the_operator_number_prediction(qmc_sse, tmp_path):
    """qmc-sse pt=1 accepted no swap in 1.6e6 tries on a 12-T ladder (16-site pyrochlore, J+- = 0.04,
    T = 0.0068-0.024, equal steps in ln T). Not a defect: the SSE swap ratio
    (beta_b/beta_a)^(n_a - n_b) is set by the operator number n, whose Poisson width sqrt(<n>) ~ 109 is small next to
    the gap between neighbours (~1300, 12 widths). Checks (1) the measured swap rate per pair equals
    sse.pt_swap_acceptance from the run's own <n> and <n^2> (graded spacings, acceptance 0.48 .. 0.04; a wrong ratio
    would not agree); (2) that 12-T ladder is predicted to swap < 1e-5 at every pair, with <n> T = 80.48 measured
    there; (3) sse.pt_ladder keeps the anchors and predicts >= the target everywhere (71 replicas for that ladder)."""
    from qmc_suite import sse
    Ts = 0.05 * np.exp(np.cumsum([0, 0.025, 0.05, 0.075]))
    a = str(tmp_path / "a")
    r = subprocess.run([qmc_sse, f"out={a}", "allow_dirty=1", "model=pyrochlore", "cluster=pyrochlore:L=1", "Jpm=0.04",
                        "T=" + ",".join(repr(float(t)) for t in Ts), "pt=1", "therm=2000", "sweeps=20000", "bin=200",
                        "seed=11", "threads=4"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    lines = open(os.path.join(a, "thermo.csv")).read().strip().split("\n")
    head = lines[0].split(",")
    rows = np.array([[float(x) for x in l.split(",")[:-1]] for l in lines[1:]])
    col = {h: rows[:, i] for i, h in enumerate(head[:-1])}
    pred = sse.pt_swap_acceptance(col["T"], col["n"], col["n2"] - col["n"] ** 2)
    pt = [l.split(",") for l in open(os.path.join(a, "pt.csv")).read().strip().split("\n")[1:] if not l.startswith("#")]
    meas = np.array([int(x[4]) / int(x[3]) for x in pt[:-1]])
    assert pred[0] > 0.4 and pred[-1] < 0.06, pred
    assert np.all(np.abs(meas - pred) <= 0.2 * pred + 0.005), (meas, pred)
    T16 = np.array([0.00679098503, 0.00762698586, 0.00856590215, 0.00962040327, 0.0108047182, 0.0121348277,
                    0.0136286796, 0.0153064314, 0.017190722, 0.0193069773, 0.0216837531, 0.0243531207])
    assert np.all(sse.pt_swap_acceptance(T16, 80.48 / T16) < 1e-5)
    L = sse.pt_ladder(T16, 80.48, 0.25)
    assert np.all(np.isin(T16, L)) and np.all(np.diff(L) > 0) and len(L) == 71
    assert np.min(sse.pt_swap_acceptance(L, 80.48 / L)) >= 0.25
    with pytest.raises(ValueError):
        sse.pt_ladder(T16[::-1], 80.48)


def test_sse_pt0_keeps_checkpoint_hash(qmc_sse, tmp_path):
    """pt=0 (default) leaves qmc-sse as without replica exchange: no pt.csv, no pt record in the manifest, and a run stopped by this
    build resumes with the pt keys given explicitly as 0 (they are not part of the checkpoint hash then)."""
    a = str(tmp_path / "a")
    args = [f"out={a}", "allow_dirty=1", "model=xxz", "cluster=chain:L=8", "T=0.5,1", "sweeps=400", "therm=40", "bin=10"]
    assert subprocess.run([qmc_sse, *args, "stop_after=100"], capture_output=True).returncode == 0
    r = subprocess.run([qmc_sse, *args, "resume=1", "pt=0", "pt_feedback=0"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert not os.path.exists(os.path.join(a, "pt.csv")) and "pt" not in json.load(open(os.path.join(a, "manifest.json")))
