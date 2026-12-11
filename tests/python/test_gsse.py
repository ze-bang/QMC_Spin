"""Stage S7, the general directed-loop SSE (SseGeneral, qmc-gsse): exit tables satisfy detailed balance with the least
bounce, every estimator agrees with exact thermal averages on small models of every kind the engine takes (spin 1/2, 1,
3/2, mixed spins, U(1) and not, one-site vertices, free sites, field-split sectors), and the qmc-gsse run folder is
deterministic, resumable and refuses with the reason.

Pass rule for QMC vs exact (as test_sse_xxz.py): over all points of one model chi^2 p >= 0.001 and no |z| > 4.5. Seeds
are fixed, so the tests are deterministic."""
import csv
import json
import os
import subprocess

import numpy as np
import pytest
from scipy.stats import chi2

import qmc_suite as q
from qmc_suite import spinmodel as smf


def tables(doc, **kw):
    return q.GsseTables(q.read_spin_model(json.dumps(smf.explicit_document(doc))), **kw)


def ring(N, S, J=(1.0, 1.0, 1.0), D=0.0, h=(0.0, 0.0, 0.0), open_=False):
    terms = [{"exchange": list(J), "sites": [i, (i + 1) % N]} for i in range(N - (1 if open_ else 0))]
    if D:
        terms += [{"single_ion": D, "sites": [i]} for i in range(N)]
    if any(h):
        terms += [{"field": list(h), "sites": [i]} for i in range(N)]
    return {"format": "spin_model/1", "N": N, "S": S, "terms": terms}


MODELS = {
    "heis_half_4": ring(4, 0.5),
    "xxz_half_6_field": ring(6, 0.5, J=(1.0, 1.0, 0.6), h=(0, 0, -0.3)),
    "spin1_D_4": ring(4, 1, D=0.5),
    "spin32_open_4": ring(4, 1.5, J=(1.0, 1.0, 1.2), D=0.3, open_=True),
    "mixed_4": ring(4, [0.5, 1, 0.5, 1]),
    "tfim_4": ring(4, 0.5, J=(0.0, 0.0, -1.0), h=(-0.6, 0.0, 0.0)),
    "ferro_xy_5": ring(5, 0.5, J=(-1.0, -1.0, 0.3)),          # odd ring, ferromagnetic XY: no gauge needed
    # spin 1 with a transverse single-ion term (Sx^2: Delta m = 2 elements) and a free site (2) and a site without bonds
    # but with its own terms (3: a one-site vertex)
    "onsite_mix": {"format": "spin_model/1", "N": 4, "S": [1, 1, 0.5, 1],
                   "terms": [{"exchange": [1.0, 1.0, 0.5], "sites": [0, 1]},
                             {"single_ion": [[-0.4, 0, 0], [0, 0, 0], [0, 0, 0]], "sites": [0]},
                             {"field": [-0.3, 0, 0.2], "sites": [3]}, {"single_ion": -0.2, "sites": [3]}]},
}
TEMPS = {"heis_half_4": (0.3, 1.0), "xxz_half_6_field": (0.4, 1.0), "spin1_D_4": (0.5, 1.5), "spin32_open_4": (0.7, 2.0),
         "mixed_4": (0.4, 1.0), "tfim_4": (0.3, 1.0), "ferro_xy_5": (0.4, 1.2), "onsite_mix": (0.4, 1.2)}


def legs(info):
    ns, d0, d1 = info[0], info[1], info[2]
    dims = [d0, d1] if ns == 2 else [d0]
    ld = dims + dims
    st = [1]
    for x in ld[:-1]:
        st.append(st[-1] * x)
    return ld, st


@pytest.mark.parametrize("name", sorted(MODELS))
def test_exit_tables_detailed_balance(name):
    t = tables(MODELS[name])
    for k in range(t.n_types):
        info = t.type_info(k)
        ld, st = legs(info)
        L = len(ld)
        W = np.asarray(t.weights(k))
        val = lambda s, l: (s // st[l]) % ld[l]   # noqa: E731
        for s in np.nonzero(W > 0)[0]:
            for e in range(L):
                for d in (0, 1):
                    nv = val(s, e) + (1 if d == 0 else -1)
                    if not 0 <= nv < ld[e]:
                        continue
                    p = np.asarray(t.exit_probs(k, int(s), e, d))
                    assert abs(p.sum() - 1) < 1e-12 and np.all(p >= -1e-15)
                    u = s + (nv - val(s, e)) * st[e]
                    tot, wmax = 0.0, 0.0
                    for x in range(L):
                        for dx in (0, 1):
                            if p[2 * x + dx] <= 0:
                                continue
                            v2 = val(u, x) + (1 if dx == 0 else -1)
                            s2 = u + (v2 - val(u, x)) * st[x]
                            assert W[s2] > 0
                            back = t.exit_probs(k, int(s2), x, 1 - dx)[2 * e + (1 - d)]
                            assert abs(W[s] * p[2 * x + dx] - W[s2] * back) < 1e-12 * W.max()
                    # least bounce: the bounce weight is max(0, 2 w_max - total) of the linked set
                    ws = []
                    for y in range(L):
                        for dy in (0, 1):
                            v2 = val(u, y) + (1 if dy == 0 else -1)
                            if 0 <= v2 < ld[y] and W[u + (v2 - val(u, y)) * st[y]] > 0:
                                ws.append(W[u + (v2 - val(u, y)) * st[y]])
                    tot, wmax = sum(ws), max(ws)
                    bounce = p[2 * e + (1 - d)] * W[s]
                    if W[s] < wmax or 2 * wmax <= tot:
                        assert bounce < 1e-12 * W.max()
                    else:
                        assert abs(bounce - (2 * wmax - tot)) < 1e-10 * W.max()
                    # open loops: the same balance with death (-> u) and birth (from u)
                    po = np.asarray(t.open_exit_probs(k, int(s), e, d))
                    assert abs(po.sum() - 1) < 1e-12
                    for x in range(L):
                        for dx in (0, 1):
                            if po[2 * x + dx] <= 0:
                                continue
                            v2 = val(u, x) + (1 if dx == 0 else -1)
                            s2 = u + (v2 - val(u, x)) * st[x]
                            back = t.open_exit_probs(k, int(s2), x, 1 - dx)[2 * e + (1 - d)]
                            assert abs(W[s] * po[2 * x + dx] - W[s2] * back) < 1e-12 * W.max()
                    if po[2 * L] > 0:
                        assert W[u] > 0
                        assert abs(W[s] * po[2 * L] - W[u] * t.birth_probs(k, int(u))[2 * e + (1 - d)]) < 1e-12 * W.max()
                    else:
                        assert W[u] == 0 or t.birth_probs(k, int(u))[2 * e + (1 - d)] == 0


def run_inproc(t, T, sweeps=20000, therm=2000, seed=1, binlen=100):
    names = t.obs_names()
    out = []
    for k, temp in enumerate(T):
        r = q.SseGeneral(t, 1.0 / temp)
        rng = q.Rng(seed, k)
        r.randomize(rng)
        r.run(rng, therm, False)
        r.adapt = False
        x = np.asarray(r.run(rng, sweeps, True)).reshape(sweeps, len(names))
        assert r.check() == ""
        B = x.reshape(-1, binlen, len(names)).mean(1)
        out.append(B)
    return names, out


def jack(B, f):
    n = len(B)
    full = f(B.mean(0))
    loo = np.array([f((B.sum(0) - B[i]) / (n - 1)) for i in range(n)])
    return full, np.sqrt((n - 1) / n * np.sum((loo - loo.mean()) ** 2))


def test_open_loops_only_where_needed():
    assert tables(MODELS["tfim_4"]).has_odd and tables(MODELS["onsite_mix"]).has_odd
    for name in ("heis_half_4", "spin1_D_4", "spin32_open_4", "mixed_4", "xxz_half_6_field", "ferro_xy_5"):
        assert not tables(MODELS[name]).has_odd


@pytest.mark.parametrize("name", sorted(MODELS))
def test_estimators_against_exact(name):
    doc = MODELS[name]
    t = tables(doc)
    T = TEMPS[name]
    names, bins = run_inproc(t, T)
    ix = {n: i for i, n in enumerate(names)}
    pat = list(t.pattern) if len(t.pattern) else None
    ref = smf.thermal_reference(doc, T, pattern=pat)
    N = t.N
    zs = []
    for k, temp in enumerate(T):
        B = bins[k]
        beta = 1 / temp
        got = {
            "E": (B[:, ix["E"]].mean(), B[:, ix["E"]].std(ddof=1) / np.sqrt(len(B))),
            "M2": (B[:, ix["M2"]].mean(), B[:, ix["M2"]].std(ddof=1) / np.sqrt(len(B))),
            "C": jack(B, lambda m: (m[ix["n2"]] - m[ix["n"]] ** 2 - m[ix["n"]]) / N),
            "chiz": jack(B, lambda m: m[ix["Xz"]] - beta * N * m[ix["M"]] ** 2),
        }
        if pat:
            got["Ms2"] = (B[:, ix["Ms2"]].mean(), B[:, ix["Ms2"]].std(ddof=1) / np.sqrt(len(B)))
            got["chis"] = jack(B, lambda m: m[ix["Xs"]] - beta * N * m[ix["Ms"]] ** 2)
        for key, (v, e) in got.items():
            zs.append(((v - ref[key][k]) / e, key, temp))
    z = np.array([x[0] for x in zs])
    p = chi2.sf(float(np.sum(z ** 2)), len(z))
    assert np.all(np.isfinite(z)) and np.max(np.abs(z)) <= 4.5 and p >= 1e-3, [(round(a, 2), b, c) for a, b, c in zs]


def test_sector_energies_and_the_gap():
    # Heisenberg ring of 4 spins 1/2 in a field h along z (levels: S = 0 at -2 and 0, S = 1 at -1 and 0, S = 2 at 1):
    # with h = 0.95 the lowest levels of the sectors S^z = 0 and 1 lie 0.05 apart and every other level of those
    # sectors 1 higher, so at T = 0.1 the sector energies are the lowest levels (to e^-9) and the gap to the triplet
    # E(1) - E(0) + h = 1.
    h = 0.95
    doc = ring(4, 0.5, h=(0, 0, -h))
    t = tables(doc)
    t.set_sectors([0.0, 1.0])
    T = (0.1,)
    names, bins = run_inproc(t, T, sweeps=40000)
    ix = {n: i for i, n in enumerate(names)}
    B = bins[0]
    beta = 1 / T[0]
    E = {}
    for m in (0, 1):
        E[m] = jack(B, lambda x, m=m: (t.shift - x[ix[f"nw{m}"]] / (x[ix[f"w{m}"]] * beta)) / t.N)
        assert 0.1 < B[:, ix[f"w{m}"]].mean() < 0.9
    sm = smf.sm()
    lows = sm.ed.lowest_by_sector(sm.load(smf.explicit_document(doc)))
    for m in (0, 1):
        assert abs(E[m][0] - lows[2 * m] / 4) <= 4.5 * E[m][1], (m, E[m], lows[2 * m] / 4)
    gap = (E[1][0] - E[0][0]) * 4 + h
    assert abs((lows[2] - lows[0]) + h - 1.0) < 1e-12
    assert abs(gap - 1.0) <= 4.5 * 4 * np.hypot(E[0][1], E[1][1])


def test_sectors_refused_without_u1():
    t = tables(MODELS["tfim_4"])
    with pytest.raises(ValueError, match="does not conserve"):
        t.set_sectors([0.0])


@pytest.fixture(scope="module")
def qmc_gsse():
    from qmc_suite.api import find_program
    return find_program("qmc-gsse")


def _run(prog, args, check=True):
    r = subprocess.run([prog] + args, capture_output=True, text=True)
    if check and r.returncode:
        raise AssertionError(r.stderr)
    return r


def test_program_run_folder_determinism_and_resume(tmp_path, qmc_gsse):
    mpath = tmp_path / "m.json"
    h = smf.write_explicit(MODELS["spin1_D_4"], mpath)
    base = [f"model={mpath}", "T=0.5,1.5", "sweeps=4000", "therm=500", "bin=50", "seed=3", "threads=2"]
    _run(qmc_gsse, base + [f"out={tmp_path / 'a'}"])
    _run(qmc_gsse, base + [f"out={tmp_path / 'b'}", "threads=1"])
    a = (tmp_path / "a" / "bins.jsonl").read_text()
    assert a == (tmp_path / "b" / "bins.jsonl").read_text()
    man = json.loads((tmp_path / "a" / "manifest.json").read_text())
    assert man["status"] == "complete" and man["model"]["spin_model_hash"] == h and man["program"] == "qmc-gsse"
    # stop and resume = one run
    r = _run(qmc_gsse, base + [f"out={tmp_path / 'c'}", "stop_after=2000"])
    assert "stopped after" in r.stdout
    _run(qmc_gsse, base + [f"out={tmp_path / 'c'}", "resume=1"])
    assert (tmp_path / "c" / "bins.jsonl").read_text() == a
    res = q.read_thermo(tmp_path / "a")
    for k in ("E", "C", "chiz", "chis"):
        assert k in res
    # never overwritten
    r = _run(qmc_gsse, base + [f"out={tmp_path / 'a'}"], check=False)
    assert r.returncode == 1 and "refusing to overwrite" in r.stderr


def test_program_refuses_with_the_reason(tmp_path, qmc_gsse):
    sm = smf.sm()
    mpath = tmp_path / "tri.json"
    smf.write_explicit(sm.examples.load("triangular_xxz"), mpath)
    r = _run(qmc_gsse, [f"model={mpath}", "T=1", f"out={tmp_path / 'x'}"], check=False)
    assert r.returncode == 3 and "frustrated" in r.stderr and "cycle through sites" in r.stderr
    assert not (tmp_path / "x").exists()
    r = _run(qmc_gsse, [f"model={sm.examples.path('xxz_chain')}", "T=1", f"out={tmp_path / 'y'}"], check=False)
    assert r.returncode == 3 and "lattice form" in r.stderr
    mpath = tmp_path / "chain.json"
    smf.write_explicit(sm.examples.load("xxz_chain"), mpath)
    r = _run(qmc_gsse, [f"model={mpath}", "dry=1"])
    assert "sign-free under gauge: pi rotation about the local z axis on 8 of 16 sites" in r.stdout
    with pytest.raises(RuntimeError, match="frustrated"):
        smf.run_gsse(sm.examples.load("kagome_heisenberg"), tmp_path / "k", T=[1.0], sweeps=10, therm=10)


def test_loop_count_recovers_after_long_loops():
    """Loops per sweep after very long loops early in thermalization. 12-site transverse-field Ising ring at the critical
    field (H = -sum S^z S^z - 0.5 sum S^x), T = 0.005, from randomize(), the hang guard lowered to 100 (4n + 100) visits
    so that runaway loops are cheap; seeds 1-8, 400 sweeps each. At least 3 seeds make a loop phase of more than
    50 x 2n visits in the first 20 sweeps (undone by the hang guard or closed). Every seed keeps >= 10 loops per sweep
    after sweep 20 and ends with >= 50. Earlier builds set 1 loop per sweep after such a phase and kept it: seeds 2, 3
    and 5 still had 1 or 2 after 400 sweeps."""
    tab = tables(ring(12, 0.5, J=(0.0, 0.0, -1.0), h=(-0.5, 0.0, 0.0)))
    events = 0
    for seed in range(1, 9):
        s = q.SseGeneral(tab, 200.0)
        r = q.Rng(seed, 0)
        s.randomize(r)
        s.loop_cap = 100.0
        big, nl = 0.0, []
        for k in range(400):
            v0 = s.stats()[2]
            s.sweep(r)
            if k < 20:
                big = max(big, (s.stats()[2] - v0) / (2.0 * max(s.n, 1)))
            nl.append(s.nloops)
        events += big > 50
        assert min(nl[20:]) >= 10 and nl[-1] >= 50, (seed, min(nl[20:]), nl[-1])
    assert events >= 3


def test_undo_record_bounded_by_string_length():
    """The hang guard's undo record of a loop holds at most n + 64 entries (capacity <= 2 (n + 64), n the longest string
    so far) however long the loop runs. 12-site transverse-field Ising ring at the critical field, T = 0.005, from
    randomize(), the hang guard lowered to 10 (4n + 100) visits; seeds 1-8, 40 sweeps. In at least 2 seeds the hang
    guard undoes a loop (one of > ~38 n visits), and every undone loop restores a consistent configuration (check()).
    Earlier builds kept one 16-byte entry per visit, up to loop_cap (4n + 100) entries: ~3.5 GB for one runaway loop at
    n ~ 5900 with the default loop_cap 1e4."""
    tab = tables(ring(12, 0.5, J=(0.0, 0.0, -1.0), h=(-0.5, 0.0, 0.0)))
    undone = 0
    for seed in range(1, 9):
        s = q.SseGeneral(tab, 200.0)
        r = q.Rng(seed, 0)
        s.randomize(r)
        s.loop_cap = 10.0
        nmax = 0
        for k in range(40):
            s.sweep(r)
            nmax = max(nmax, s.n)
            assert s.undo_capacity <= 2 * (nmax + 64), (seed, k, s.undo_capacity, nmax)
            assert s.check() == "", (seed, k, s.check())
        undone += s.stats()[4] > 0
    assert undone >= 2, undone


def test_program_flags_few_loops(tmp_path, qmc_gsse):
    """thermo.csv flags few-loops when the measuring sweeps ask for over 4 times the loops per sweep that thermalization
    fixed: with therm=0 the run keeps 1 loop per sweep on a string of ~600 operators; with therm=1000 it does not."""
    mpath = tmp_path / "tfim12.json"
    smf.write_explicit(ring(12, 0.5, J=(0.0, 0.0, -1.0), h=(-0.5, 0.0, 0.0)), mpath)
    flags = {}
    for therm in (0, 1000):
        out = tmp_path / f"t{therm}"
        _run(qmc_gsse, [f"model={mpath}", "T=0.05", "sweeps=2000", f"therm={therm}", "bin=50", "seed=2", f"out={out}"])
        row = list(csv.DictReader((out / "thermo.csv").open()))[0]
        loops = list(csv.DictReader((out / "loops.csv").open()))[0]
        flags[therm] = (row["flags"].split(";"), int(loops["nloops"]))
    assert "few-loops" in flags[0][0] and flags[0][1] == 1, flags
    assert "few-loops" not in flags[1000][0] and flags[1000][1] > 4, flags
