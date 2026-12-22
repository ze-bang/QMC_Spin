"""Command line and Python API: --help with every key and its default, refusal of unknown keys with the closest key,
config files for every program, the run_* functions, `qmc batch`, the GIL released during in-process runs, and the
names removed in 2.0.0 refused with their replacement."""
import importlib
import os
import subprocess
import threading
import time

import numpy as np
import pytest

import qmc_suite as q
from qmc_suite import cli
from qmc_suite.api import read_thermo, run_sse

SMALL_SSE = ["model=xxz", "cluster=chain:L=8", "T=0.5,1", "sweeps=400", "therm=40", "bin=10", "allow_dirty=1"]


@pytest.mark.parametrize("prog,keys", [("qmc_sse", ["Jxy=1", "pt_feedback=0", "eps=auto", "config="]),
                                       ("qmc_worm", ["lam=0", "hex=0", "steps=0", "config="]),
                                       ("qmc_tfim", ["dist=delta", "pt=1", "tet_pairs=1", "config="]),
                                       ("qmc_ice", ["sector=any", "sweeps=1000", "config="])])
def test_help_lists_every_key_with_default(request, prog, keys):
    exe = request.getfixturevalue(prog)
    r = subprocess.run([exe, "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "Options" in r.stdout
    for k in keys:
        assert k in r.stdout, (k, r.stdout)


def test_unknown_key_is_refused_with_suggestion(qmc_sse, qmc_tfim, tmp_path):
    r = subprocess.run([qmc_sse, "Jxx=1", f"out={tmp_path / 'a'}"], capture_output=True, text=True)
    assert r.returncode == 2 and "did you mean 'Jxy'" in r.stderr, r.stderr
    assert not (tmp_path / "a").exists()
    cfg = tmp_path / "c.toml"
    cfg.write_text("swepes = 100\n")
    r = subprocess.run([qmc_tfim, f"config={cfg}", f"out={tmp_path / 'b'}"], capture_output=True, text=True)
    assert r.returncode != 0 and "did you mean 'sweeps'" in r.stderr, r.stderr


def test_config_file_equals_command_line(qmc_tfim, tmp_path):
    """qmc-tfim (like every program) reads the same keys from a config file; the command line overrides it."""
    opts = {"cluster": '"pyrochlore:L=1"', "Jzz": "1", "h": "0.5", "value": "0.4", "T": "[0.5, 1.0]", "sweeps": "200",
            "therm": "20", "bin": "10", "seed": "7", "pt": "false", "allow_dirty": "true"}
    cfg = tmp_path / "run.toml"
    cfg.write_text("# config file: flat TOML\n" + "".join(f"{k} = {v}  # comment\n" for k, v in opts.items()))
    a, b = tmp_path / "a", tmp_path / "b"
    assert subprocess.run([qmc_tfim, f"config={cfg}", f"out={a}", "seed=9"], capture_output=True).returncode == 0
    cl = ["cluster=pyrochlore:L=1", "Jzz=1", "h=0.5", "value=0.4", "T=0.5,1.0", "sweeps=200", "therm=20", "bin=10",
          "seed=9", "pt=0", "allow_dirty=1"]
    assert subprocess.run([qmc_tfim, *cl, f"out={b}"], capture_output=True).returncode == 0
    assert (a / "thermo.csv").read_text() == (b / "thermo.csv").read_text()
    assert (a / "bins.jsonl").read_text() == (b / "bins.jsonl").read_text()


def test_run_sse_api(qmc_sse, tmp_path):
    r = run_sse(tmp_path / "a", cluster="chain:L=8", T=[0.5, 1.0], sweeps=400, therm=40, bin=10, allow_dirty=True)
    assert list(r.T) == [0.5, 1.0] and r.folder == tmp_path / "a"
    E, dE = r["E"]
    assert E.shape == (2,) and np.all(np.isfinite(E)) and np.all(dE > 0)
    assert "E" in r and "C" in r.names and "T = 0.5" in r.table("E")
    same = read_thermo(tmp_path / "a")
    assert np.array_equal(same["E"][0], E) and r.manifest["config"]["cluster"] == "chain:L=8"
    with pytest.raises(RuntimeError, match="did you mean 'Jxy'"):
        run_sse(tmp_path / "b", Jxx=1.0, T=[1.0])
    with pytest.raises(RuntimeError, match="exists"):
        run_sse(tmp_path / "a", cluster="chain:L=8", T=[0.5, 1.0], sweeps=400, therm=40, bin=10, allow_dirty=True)


def test_qmc_engine_passthrough(qmc_sse, tmp_path):
    assert cli.main(["sse", *SMALL_SSE, f"out={tmp_path / 'a'}"]) == 0
    assert (tmp_path / "a" / "thermo.csv").exists()


def test_batch_runs_every_combination_in_parallel(qmc_sse, tmp_path):
    out = str(tmp_path / "x_s{seed}_{cluster}")
    rc = cli.main(["batch", "-j", "2", "--vary", "seed=1..2", "--vary", "cluster=chain:L=8/chain:L=10", "sse",
                   "model=xxz", "T=0.5", "sweeps=200", "therm=20", "bin=10", "allow_dirty=1", f"out={out}"])
    assert rc == 0
    folders = sorted(p.name for p in tmp_path.iterdir())
    assert folders == ["x_s1_chain:L=10", "x_s1_chain:L=8", "x_s2_chain:L=10", "x_s2_chain:L=8"]
    e1 = read_thermo(tmp_path / "x_s1_chain:L=8")["E"][0]
    e2 = read_thermo(tmp_path / "x_s2_chain:L=8")["E"][0]
    assert e1[0] != e2[0]                                           # different seeds, different chains
    with pytest.raises(ValueError, match="share an out folder"):
        cli.batch_plan("qmc-sse", ["T=0.5", f"out={tmp_path / 'y'}"], ["seed=1..3"])
    with pytest.raises(ValueError, match="both"):
        cli.batch_plan("qmc-sse", ["seed=1", "out=z{seed}"], ["seed=1..3"])
    plan = cli.batch_plan("qmc-sse", ["T=0.5", "out=z_{seed}"], ["seed=3..5"])
    assert [p[-2:] for p in plan] == [["seed=3", "threads=1"], ["seed=4", "threads=1"], ["seed=5", "threads=1"]]


def test_batch_does_not_pass_thread_binding(monkeypatch, tmp_path):
    """With OMP_PROC_BIND or OMP_PLACES set, every qmc-* program (an OpenMP program) pins itself to the first core it
    may use; passed on to the runs of a batch, they put all of them on that one core."""
    monkeypatch.setenv("OMP_PROC_BIND", "spread")
    monkeypatch.setenv("OMP_PLACES", "cores")
    seen = []

    def fake_run(args, **kw):
        seen.append(kw.get("env"))
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    monkeypatch.setattr("qmc_suite.api.find_program", lambda prog: "qmc-sse")
    assert cli.run_batch("sse", ["T=0.5", f"out={tmp_path}/s{{seed}}"], ["seed=1..3"], jobs=2) == 0
    assert len(seen) == 3
    for env in seen:
        assert env is not None and "PATH" in env
        assert not any(k in env for k in cli.BINDING_VARS)


def test_in_process_run_releases_the_gil():
    """SseXxz.run releases the GIL: another Python thread keeps running while it works."""
    cl = q.Cluster.named("chain:L=64")
    m = q.xxz(cl, 1, 1.0, 1.0)
    assert q.find_gauge(m)
    tab = q.XxzTables(m, q.XxzMeasure(), -1.0)
    s = q.SseXxz(tab, 20.0)
    r = q.Rng(1, 0)
    s.randomize(r)
    s.run(r, 200, False, False)
    done = threading.Event()
    t = threading.Thread(target=lambda: (s.run(r, 20000, True, False), done.set()))
    stamps, k = [], 0
    t.start()
    while not done.is_set():                    # with the GIL held by run(), this loop would stall for its whole length
        k += 1
        if k % 1000 == 0:
            stamps.append(time.perf_counter())
    t.join()
    dur = stamps[-1] - stamps[0]
    assert len(stamps) > 10 and dur > 0.05, (len(stamps), dur)
    assert np.max(np.diff(stamps)) < 0.5 * dur, (np.max(np.diff(stamps)), dur)


@pytest.mark.parametrize("module,name,use", [("qmc_suite", "run_ice", "run_program"),
                                             ("qmc_suite.api", "run_ice", "run_program"),
                                             ("qmc_suite", "min_image_displacements", "bond_displacements"),
                                             ("qmc_suite.spinmodel", "site_permutation", "lattice_document")])
def test_removed_name_is_refused_with_its_replacement(module, name, use):
    mod = importlib.import_module(module)
    with pytest.raises(ImportError, match=f"{name} was removed in qmc_suite 2.0.0; use .*{use}"):
        getattr(mod, name)
    with pytest.raises(ImportError, match=use):
        exec(f"from {module} import {name}", {})
    assert not hasattr(mod, "no_such_name")
