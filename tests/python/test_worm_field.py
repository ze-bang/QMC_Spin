"""qmc-worm with a field direction (field=), per-site transverse fields (dist=, delta_file=) and world-line flips
(lineflip=): the projected magnetization and its estimators (Mn, chin = dMn/dh, dMndT, Sz<g>) against dense ED, the
frozen-site pitfall the line flips fix, the time averages, the exact references themselves, the hexagon moves with
random transverse fields, and the run folder (disorder.json, manifest, columns, determinism, resume, refusals).

Pass rule for QMC vs exact as in test_worm.py: per observable over its temperatures chi^2 p >= 0.001 and no |z| > 4.5,
with in-run jackknife errors over long bins. Seeds are fixed, so the tests are deterministic."""
import json
import os
import subprocess

import numpy as np
import pytest
from scipy.stats import chi2

import qmc_suite as q
from qmc_suite import exact, worm


def agree(r, ex, keys, zmax=4.5, pmin=1e-3):
    for k in keys:
        z = np.ravel((np.asarray(r[k][0]) - np.asarray(ex[k])) / np.asarray(r[k][1]))
        p = chi2.sf(float(np.sum(z ** 2)), len(z))
        assert np.all(np.isfinite(z)) and np.max(np.abs(z)) <= zmax and p >= pmin, (k, np.round(z, 2), p)


MW6 = [1.0, -1 / 3, -1 / 3, 1.0, -1 / 3, -1 / 3]
GROUPS6 = [0, 1, 2, 0, 1, 2]


def model6(h=0.7):
    """6-site ring plus one diagonal: zz and hop (>= 0) of different strengths, a field -h sum_i mw_i S^z_i and
    per-site transverse fields, zero on three sites."""
    n = 6
    b = [[i, (i + 1) % n] for i in range(n)] + [[0, 3]]
    m = q.Model(n)
    m.add("zz", b, [1.0, 0.8, 1.2, 1.0, 0.9, 1.1, 0.6])
    m.add("hop", b, [0.3, 0.2, 0.35, 0.25, 0.3, 0.2, 0.15])
    m.add("hz", [[i] for i in range(n)], [-h * x for x in MW6])
    m.add("hx", [[i] for i in range(n)], [0.4, 0.0, 0.25, 0.0, 0.3, 0.0])
    return m


def spec6():
    sp = q.worm_spec_plain(6)
    sp.group = GROUPS6
    sp.group_names = ["0", "1", "2"]
    sp.mw = MW6
    sp.mnorm = 1.5
    return sp


# ---------------------------------------------------------------------------------------------- exact references
def test_projected_chin_is_dM_dh():
    """The dense-ED Kubo susceptibility equals the field derivative of <M> (central difference), where M does not
    commute with H (hops and transverse fields)."""
    Ts = [0.3, 1.0]
    d = 1e-4
    r = exact.projected(model6(), Ts, MW6, 1.5, GROUPS6)
    p, m = exact.projected(model6(0.7 + d), Ts, MW6, 1.5, GROUPS6), exact.projected(model6(0.7 - d), Ts, MW6, 1.5, GROUPS6)
    assert np.allclose(r["chin"], (p["Mn"] - m["Mn"]) / (2 * d), rtol=1e-6, atol=1e-9), (r["chin"], (p["Mn"] - m["Mn"]) / (2 * d))
    # and dMndT is the temperature derivative of <M>
    t = 1e-5
    r1, r2 = exact.projected(model6(), [x + t for x in Ts], MW6, 1.5, GROUPS6), exact.projected(model6(), [x - t for x in Ts], MW6, 1.5, GROUPS6)
    assert np.allclose(r["dMndT"], (r1["Mn"] - r2["Mn"]) / (2 * t), rtol=1e-5, atol=1e-8)


def test_trace_projected_equals_dense_ed():
    """The complete-basis Lanczos trace (the 16-site reference of the validation) equals dense ED on the 6-site model
    (full Krylov space)."""
    Ts = [0.2, 0.7, 3.0]
    a = exact.projected(model6(), Ts, MW6, 1.5, GROUPS6)
    b = exact.trace_projected(model6(), Ts, MW6, 1.5, GROUPS6, krylov=64, block=16)
    for k in ("E", "C", "Mn", "dMndT", "Sz0", "Sz1", "Sz2"):
        assert np.allclose(a[k], b[k], rtol=1e-9, atol=1e-10), (k, a[k], b[k])


# ------------------------------------------------------------------------------------------- estimators vs ED
def test_worm_projected_m_vs_ed():
    """Mn, chin = dMn/dh, dMndT and Sz<g> (time averages at 4 points per sweep) with hops, per-site fields and
    per-site transverse fields (zero on half the sites), world-line flips on; E and C as before."""
    Ts = [0.4, 1.0]
    sp = spec6()
    r = worm.simulate(model6(), sp, Ts, sweeps=20000, therm=2000, steps=100, seed=31, lineflip=1.0, check_every=5000)
    ex = exact.projected(model6(), Ts, MW6, 1.5, GROUPS6)
    agree(r, ex, ["E", "C", "Mn", "chin", "dMndT", "Sz0", "Sz1", "Sz2"])
    assert all(s[1] > 0 for s in r["line_stats"])                   # line flips accepted


def ring4():
    """4-site ring at J+- = 0, transverse fields on sites 0 and 2 only (sites 1 and 3 carry no event of their own)."""
    n = 4
    m = q.Model(n)
    m.add("zz", [[i, (i + 1) % n] for i in range(n)], [1.0] * n)
    m.add("hz", [[i] for i in range(n)], [-0.3] * n)
    m.add("hx", [[i] for i in range(n)], [0.5, 0.0, 0.5, 0.0])
    sp = q.worm_spec_plain(n)
    sp.group = [0, 1, 0, 1]
    sp.group_names = ["0", "1"]
    sp.mw = [1.0] * n
    sp.mnorm = 4.0
    return m, sp


def test_site_without_field_flips_by_worm_and_by_line_flips():
    """A site with no transverse field and no hop partner changes state through a worm that wraps the whole time circle
    (head and tail on one site: closing on either arc). Round 1 of the validation assumed it froze without line flips;
    it does not. Both the plain worm and the line flips reach equilibrium from the all-up start."""
    m, sp = ring4()
    Ts = [0.5]
    ex = exact.projected(m, Ts, sp.mw, 4.0, sp.group)
    assert ex["Sz1"][0] < 0.45                                       # the start state is far from equilibrium
    a = worm.simulate(m, sp, Ts, sweeps=20000, therm=1000, steps=50, seed=3, init=[1, 1, 1, 1])
    agree(a, ex, ["E", "Mn", "Sz0", "Sz1"])
    b = worm.simulate(m, sp, Ts, sweeps=20000, therm=1000, steps=50, seed=4, init=[1, 1, 1, 1], lineflip=1.0)
    agree(b, ex, ["E", "C", "Mn", "chin", "Sz0", "Sz1"])


def strong6(lamx=(6.0, 0.0, 5.0, 0.0, 0.0, 0.0)):
    """6-site ring plus a diagonal at J+- = 0 with two strong transverse fields (lam beta ~ 100 at T = 0.05: ~100 field
    nodes per strong site) and a field: a few sites with a broad transverse field among sites with none."""
    n = 6
    b = [[i, (i + 1) % n] for i in range(n)] + [[0, 3]]
    m = q.Model(n)
    m.add("zz", b, [1.0, 0.8, 1.2, 1.0, 0.9, 1.1, 0.6])
    m.add("hz", [[i] for i in range(n)], [-0.7 * x for x in MW6])
    m.add("hx", [[i] for i in range(n)], list(lamx))
    return m


def test_trap_field_nodes_relax_slowly_without_field_moves():
    """Reproduction (seen at L = 3, J+- = 0, strong Delta_i on a quarter of the sites): the worm changes the number of
    field nodes only through create + park and unpark + close. With many field nodes eta is tuned small, creations are
    rare, and the population relaxes over 10^4+ sweeps: E and the event count drift down through the whole run. Here from an empty
    start with a short run the plain worm has too few field nodes (E about 80 errors too high, a third of the exact
    event count); the field-node moves (fieldmove=) reach the exact E, C and Mn in the same budget."""
    Ts = [0.05]
    m = strong6()
    sp = spec6()
    ex = exact.projected(m, Ts, MW6, 1.5, GROUPS6)
    kw = dict(sweeps=2000, therm=200, steps=6, seed=41, init=[0] * 6, nbins=20)
    a = worm.simulate(m, sp, Ts, **kw)
    b = worm.simulate(m, sp, Ts, fieldmove=1.0, lineflip=1.0, **kw)
    za = (a["E"][0][0] - ex["E"][0]) / a["E"][1][0]
    assert za > 20, ("plain worm not slow here", a["E"], ex["E"], a["k"])
    agree(b, ex, ["E", "C", "Mn", "Sz0", "Sz1", "Sz2"])
    fs = b["field_stats"][0]                                         # (insert att, acc, remove att, acc, shift att, acc)
    assert fs[1] > 0 and fs[3] > 0 and fs[5] == fs[4] > 0, fs


def test_field_moves_vs_ed_with_hops():
    """Field-node moves with hops, per-site fields (zero on half the sites), line flips and the worm together: E, C, Mn,
    chin, dMndT, Sz<g> and X against dense ED at two temperatures; the structural self-test runs every 2000 sweeps."""
    Ts = [0.3, 1.0]
    sp = spec6()
    r = worm.simulate(model6(), sp, Ts, sweeps=20000, therm=2000, steps=100, seed=43, lineflip=1.0, fieldmove=2.0,
                      check_every=2000)
    ex = exact.projected(model6(), Ts, MW6, 1.5, GROUPS6)
    agree(r, ex, ["E", "C", "Mn", "chin", "dMndT", "Sz0", "Sz1", "Sz2"])
    assert all(f[1] > 0 and f[3] > 0 for f in r["field_stats"])


def test_field_moves_alone_vs_ed():
    """Detailed balance of the field-node moves on their own terms: at J+- = 0 with a transverse field on every site, a
    worm that is never accepted (eta tiny) leaves the field-node moves and line flips as the only updates; they must
    reproduce ED (E, C, Mn, chin, Sz<g>)."""
    Ts = [0.4, 1.5]
    m = strong6((0.6, 0.3, 0.5, 0.2, 0.45, 0.35))
    sp = spec6()
    tab = q.WormTables(m, sp)
    r = worm.simulate(m, sp, Ts, sweeps=20000, therm=1000, steps=20, seed=47, lineflip=1.0, fieldmove=1.0, eta=1e-12,
                      tables=tab, check_every=5000)
    ex = exact.projected(m, Ts, MW6, 1.5, GROUPS6)
    agree(r, ex, ["E", "C", "Mn", "chin", "Sz0", "Sz1", "Sz2"])


def test_sbar_is_the_time_average():
    """Worm.sbar (the per-site time average behind Mn and Sz<g>) equals the average of the occupation over a fine grid."""
    sp = spec6()
    tab = q.WormTables(model6(), sp)
    w = q.Worm(tab, 2.0)
    w.lineflip_rate = 0.5
    w.init([0, 1, 0, 1, 1, 0])
    r = q.Rng(5, 0)
    for _ in range(200):
        w.run(r, 1, 100, measure=False)
        if not w.inG:
            break
    assert not w.inG
    tau = (np.arange(20000) + 0.5) / 20000 * w.beta
    grid = np.array([[w.occ(s, t) for t in tau] for s in range(6)]).mean(1) - 0.5
    assert np.allclose(w.sbar(), grid, atol=2e-3), (w.sbar(), grid)


def test_worm_check_hexagons_disorder_line_flips():
    """Structural self-test every 20 sweeps (structure, action from scratch, field lists) at L = 2 with hexagon moves,
    world-line flips, field-node moves and random transverse fields (zero on a third of the sites) in a weak [111]
    field, in the regime of the stage-3 hexagon test (J+- / Jzz = 0.06, T = 0.012, lam_i <= 0.005): hexagon moves are
    accepted at the low temperature, line flips at the high one, and kinks block some. Round 1 used Delta_i up to 0.3
    at T = 0.05 (~6 field nodes on most sites), where field nodes block nearly every hexagon: 0 insertions."""
    cl = q.Cluster.named("pyrochlore:L=2")
    ds = q.DisorderSpec()
    ds.dist, ds.lo, ds.hi = "box", 0.0, 0.01
    d = [x if i % 3 else 0.0 for i, x in enumerate(q.draw_disorder(ds, cl.n, 3, 0))]
    m = q.pyrochlore_rtfim(cl, 1.0, 0.05, [1, 1, 1], d)
    zz = [t for t in m.terms if t[0] == "zz"][0]
    m.add("hop", [list(s) for s in zz[1]], [0.06] * len(zz[1]))
    sp = q.worm_spec(cl, True)
    sp.mw = [float(np.dot(q.pyrochlore_local_z(cl.sub[i]), np.ones(3) / np.sqrt(3))) for i in range(cl.n)]
    sp.mnorm = cl.n / 4
    r = q.Rng(5, 0)
    ice = q.IceSampler(cl)
    ice.set_ordered()
    ice.sample(r, 100)
    out = worm.simulate(m, sp, [0.012, 0.5], sweeps=200, therm=200, steps=2000, seed=21, hex_rate=0.3, lineflip=1.0,
                        fieldmove=1.0, init=[int(s > 0) for s in ice.spins], check_every=20)    # raises if a check fails
    att, acc, hatt, hacc, hblk = out["stats"][0]
    latt, lacc, lblk = out["line_stats"][1]
    fs = out["field_stats"][0]
    assert min(hacc) > 0 and lacc > 0 and lblk > 0 and fs[1] > 0 and np.all(np.isfinite(out["Mn"][0])), \
        (hatt, hacc, hblk, out["line_stats"], out["field_stats"])


# --------------------------------------------------------------------------------------------- qmc-worm runs
def run(exe, out, *args):
    return subprocess.run([exe, f"out={out}", "allow_dirty=1", *args], capture_output=True, text=True)


def thermo(d):
    lines = open(os.path.join(d, "thermo.csv")).read().strip().split("\n")
    head = lines[0].split(",")
    rows = [l.split(",") for l in lines[1:]]
    return {h: np.array([float(r[i]) if r[i] not in ("", "null") else np.nan for r in rows]) for i, h in enumerate(head[:-1])}


def files(d, names=("bins.jsonl", "summary.csv", "thermo.csv", "pt.csv")):
    return {f: open(os.path.join(d, f)).read() for f in names if os.path.exists(os.path.join(d, f))}


def worm_csv(d):
    lines = open(os.path.join(d, "worm.csv")).read().strip().split("\n")
    head = lines[0].split(",")
    return [dict(zip(head, l.split(","))) for l in lines[1:]]


DIS = ["dist=halflorentz", "W=0.5", "cutoff=4", "realization=2"]
ARGS = ["model=pyrochlore", "cluster=pyrochlore:L=1", "Jzz=1", "Jpm=0.2", "field=1,1,1", "h=0.8", "T=0.4,1",
        "steps=200", "therm=50", "sweeps=400", "bin=10", "seed=9"]


def test_qmc_worm_field_mode_outputs(qmc_worm, tmp_path):
    """field= and dist=: disorder.json holds qmc-tfim's draw, the manifest the realization and the direction, thermo.csv
    the new columns (Mn = sum_g (n.z_g) Sz<g> and the all-bin ratio of bins.jsonl), summary.csv the derived rows, worm.csv
    the line-flip and field-move counters; the same Delta_i given by delta_file give the same run."""
    a = str(tmp_path / "a")
    r = run(qmc_worm, a, *ARGS, *DIS)
    assert r.returncode == 0, r.stderr
    ds = q.DisorderSpec()
    ds.dist, ds.W, ds.cutoff = "halflorentz", 0.5, 4.0
    delta = list(q.draw_disorder(ds, 16, 1, 2))
    dj = json.load(open(os.path.join(a, "disorder.json")))
    assert dj["realization"] == 2 and dj["delta"] == pytest.approx(delta, rel=1e-14)
    man = json.load(open(os.path.join(a, "manifest.json")))
    assert man["disorder"]["realization"] == 2 and man["field_direction"] == [1, 1, 1] and man["lineflip"] == 1
    assert man["fieldmove"] == 1
    assert man["config"]["realization"] == "2" and "MnZ" in man["observables"]
    t = thermo(a)
    for k in ("Mn", "dMndT", "chin", "Sz0", "Sz1", "Sz2", "Sz3"):
        assert np.all(np.isfinite(t[k])) and np.all(t["d" + k] > 0), k
    assert np.allclose(t["Mn"], t["Sz0"] - (t["Sz1"] + t["Sz2"] + t["Sz3"]) / 3, rtol=1e-10, atol=1e-12)
    rows = [json.loads(l) for l in open(os.path.join(a, "bins.jsonl"))]
    for k in range(2):
        col = lambda nm: np.array([x[f"{nm}@{k}"] for x in rows])     # noqa: E731
        assert abs(col("MnZ").sum() / col("Zm").sum() - t["Mn"][k]) < 1e-12 * (1 + abs(t["Mn"][k]))
    summ = open(os.path.join(a, "summary.csv")).read()
    assert ",Mn," in summ and ",chin," in summ and ",dMndT," in summ
    w = worm_csv(a)
    assert all(int(x["line_flip_att"]) > 0 and int(x["line_flip_acc"]) > 0 for x in w)
    assert all(int(x["field_insert_acc"]) > 0 and int(x["field_remove_acc"]) > 0 and int(x["field_shift_att"]) > 0 for x in w)
    f = tmp_path / "deltas.txt"
    f.write_text("".join(repr(float(x)) + "\n" for x in delta))
    b = str(tmp_path / "b")
    assert run(qmc_worm, b, *ARGS, f"delta_file={f}").returncode == 0
    assert files(a) == files(b)


@pytest.mark.parametrize("mode", [[], ["anneal=1"], ["pt=1"]])
def test_qmc_worm_field_mode_resume(qmc_worm, tmp_path, mode):
    """Bit-identical rerun with more threads, and stop/resume (line-flip and field-move counters in the checkpoint), in
    all drivers."""
    a, b, c = (str(tmp_path / x) for x in "abc")
    assert run(qmc_worm, a, *ARGS, *DIS, *mode).returncode == 0
    assert run(qmc_worm, b, *ARGS, *DIS, *mode, "threads=2").returncode == 0
    assert files(a) == files(b)
    r = run(qmc_worm, c, *ARGS, *DIS, *mode, "stop_after=" + ("600" if "anneal=1" in mode else "200"))
    assert r.returncode == 0 and not os.path.exists(os.path.join(c, "thermo.csv")), r.stderr
    r = run(qmc_worm, c, *ARGS, *DIS, *mode, "resume=1")
    assert r.returncode == 0, r.stderr
    assert files(a) == files(c)
    if "pt=1" not in mode:
        for key in ("line_flip_att", "field_insert_att", "field_shift_att"):
            assert [x[key] for x in worm_csv(a)] == [x[key] for x in worm_csv(c)], key


def test_qmc_worm_without_new_keys_has_no_new_outputs(qmc_worm, tmp_path):
    """Without field=, dist= or delta_file= nothing new appears: no disorder.json, no new columns or observables, no
    line-flip or field-move counters (the outputs are those of earlier versions; the validation compares them byte for
    byte)."""
    a = str(tmp_path / "a")
    assert run(qmc_worm, a, "model=pyrochlore", "cluster=pyrochlore:L=1", "Jpm=0.05", "lam=0.02", "T=0.1", "steps=200",
               "therm=20", "sweeps=100", "bin=10").returncode == 0
    assert not os.path.exists(os.path.join(a, "disorder.json"))
    man = json.load(open(os.path.join(a, "manifest.json")))
    assert "Zm" not in man["observables"] and "lineflip" not in man and "disorder" not in man and "fieldmove" not in man
    assert "Mn" not in open(os.path.join(a, "thermo.csv")).readline().split(",")
    head = open(os.path.join(a, "worm.csv")).readline()
    assert "line_flip_att" not in head and "field_insert_att" not in head


def test_qmc_worm_field_refusals(qmc_worm, tmp_path):
    short = tmp_path / "short.txt"
    short.write_text("0.1\n0.2\n0.3\n")
    base = ["T=0.5", "steps=50", "therm=5", "sweeps=20", "bin=10"]
    cases = [(["model=xxz", "cluster=chain:L=8", "field=1,1,1"], "field= needs model=pyrochlore"),
             (["field=0,0,0"], "nonzero direction"),
             (["dist=delta", "value=0.3", "lam=0.1"], "exclude each other"),
             ([f"delta_file={short}"], "one Delta per site"),
             (["lineflip=2"], "lineflip"),
             (["fieldmove=-1"], "fieldmove"),
             (["field=1,1,1", "Jpm=0.2", "dist=box", "lo=-1", "hi=1"], "sign problem")]
    for k, (args, msg) in enumerate(cases):
        r = run(qmc_worm, str(tmp_path / f"r{k}"), *base, *args)
        assert r.returncode == 1 and msg in r.stderr, (args, r.stderr)
