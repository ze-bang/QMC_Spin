"""Run folders, determinism, checkpoint/resume, provenance, and the analysis CLI."""
import json
import os
import shutil
import subprocess

import numpy as np

import qmc_suite as q
from qmc_suite import analysis, cli

ARGS = ["cluster=pyrochlore:L=2", "sweeps=400", "therm=20", "bin=10", "allow_dirty=1"]


def run(exe, out, *extra):
    return subprocess.run([exe, f"out={out}", *ARGS, *extra], capture_output=True, text=True)


def files(d):
    return open(os.path.join(d, "bins.jsonl")).read(), open(os.path.join(d, "summary.csv")).read()


def test_bit_identical_rerun_and_resume(qmc_ice, tmp_path):
    a, b, c = (str(tmp_path / x) for x in "abc")
    assert run(qmc_ice, a, "seed=3").returncode == 0
    assert run(qmc_ice, b, "seed=3").returncode == 0
    assert files(a) == files(b)
    r = run(qmc_ice, c, "seed=3", "stop_after=200")
    assert r.returncode == 0 and not os.path.exists(os.path.join(c, "summary.csv"))
    with open(os.path.join(c, "bins.jsonl"), "a") as f:          # a killed job may leave lines past the checkpoint
        f.write('{"bin": 999, "flip_hex": 0}\n')
    assert run(qmc_ice, c, "seed=3", "resume=1").returncode == 0
    assert files(a) == files(c)
    assert files(a) != files(str(tmp_path / "d")) if run(qmc_ice, str(tmp_path / "d"), "seed=4").returncode == 0 else False


def test_trap_append_on_rerun(qmc_ice, tmp_path):
    """Known pitfall: a rerun into an existing output appends and duplicates rows. The programs refuse instead."""
    a = str(tmp_path / "a")
    assert run(qmc_ice, a).returncode == 0
    r = run(qmc_ice, a)
    assert r.returncode == 1 and "refusing to overwrite" in r.stderr


def test_provenance(qmc_ice, tmp_path):
    v = subprocess.run([qmc_ice, "--version"], capture_output=True, text=True).stdout
    info = q.build_info()
    assert v.startswith("# build: qmc-ice commit=" + info["commit"])
    a = str(tmp_path / "a")
    r = run(qmc_ice, a, "seed=9")
    assert r.stdout.splitlines()[0] == v.strip()
    m = json.load(open(os.path.join(a, "manifest.json")))
    assert m["build"]["commit"] == info["commit"] and m["rng"]["master_seed"] == 9 and m["status"] == "complete"
    if info["dirty"]:
        r = subprocess.run([qmc_ice, f"out={tmp_path / 'b'}"], capture_output=True, text=True)
        assert r.returncode == 1 and "dirty" in r.stderr
        assert "dirty" in open(os.path.join(a, "summary.csv")).read()


def test_analyze_and_combine(qmc_ice, tmp_path, capsys):
    runs = []
    for s in range(1, 9):
        d = str(tmp_path / f"s{s}")
        assert run(qmc_ice, d, f"seed={s}", "sector=any").returncode == 0
        runs.append(d)
    assert cli.main(["analyze", runs[0]]) == 0
    assert cli.main(["combine", "--json", *runs]) == 0
    out = json.loads(capsys.readouterr().out.split("\n", 3)[-1])
    fh = out["flip_hex"]
    assert fh["n_seeds"] == 8 and fh["error_source"] == "seeds" and 0 < fh["mean"] < 0.5
    bad = str(tmp_path / "bad")
    shutil.copytree(runs[0], bad)
    m = json.load(open(os.path.join(bad, "manifest.json")))
    m["build"]["commit"] = "other"
    json.dump(m, open(os.path.join(bad, "manifest.json"), "w"))
    assert cli.main(["combine", runs[1], bad]) == 1


def test_error_analysis_on_ar1():
    r = np.random.default_rng(0)
    rho, n = 0.8, 1 << 18
    x = np.empty(n)
    x[0] = 0
    g = r.standard_normal(n) * np.sqrt(1 - rho**2)
    for i in range(1, n):
        x[i] = rho * x[i - 1] + g[i]
    tau = (1 + rho) / (2 * (1 - rho))
    assert abs(analysis.sokal_tau(x) - tau) < 0.15 * tau
    b = analysis.binning(x)
    assert b["plateau"] and abs(b["tau_int"] - tau) < 0.2 * tau
    v, e = analysis.jackknife(lambda s: s.mean(0), x[:1000])
    assert abs(e - x[:1000].std(ddof=1) / np.sqrt(1000)) < 1e-12
    c = analysis.combine_seeds([1.0, 1.1, 0.9], [0.05, 0.05, 0.05])
    assert "n_seeds<8" in c["flags"]

