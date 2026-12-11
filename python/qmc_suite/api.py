"""High-level calls: one function per engine runs its program into a new run folder and returns the results.

    import qmc_suite as q
    r = q.run_sse("runs/heis32", cluster="chain:L=32", Jz=1, Jxy=1, T=[0.25, 0.5], sweeps=20000, therm=2000, seed=1)
    E, dE = r["E"]                  # arrays over the temperatures r.T: mean and error bar
    print(r.table("E", "C"))        # or read r.folder/thermo.csv, manifest.json, bins.jsonl yourself

Every keyword is a key of the program (`qmc-sse --help` lists them with defaults and units); lists become
comma-separated values and booleans 1/0. The run happens in a separate process, so Python threads keep running and
several runs can go in parallel (see `qmc batch` and docs/parallel.md). Errors of the program raise RuntimeError with
its message. A run folder is never overwritten: pass a new `out` (or resume=True to continue a stopped run).
"""
from __future__ import annotations

import csv
import json
import os
import pathlib
import shutil
import subprocess
import sys
import sysconfig
from dataclasses import dataclass, field

import numpy as np

PROGRAMS = ("qmc-sse", "qmc-worm", "qmc-tfim", "qmc-ice", "qmc-gsse")


def find_program(name: str) -> str:
    """Path of a qmc-* program: $QMC_BIN_DIR, $QMC_BUILD (a CMake build folder), PATH, then the scripts folder of
    this Python (where pip installs them)."""
    for d in (os.environ.get("QMC_BIN_DIR"), os.environ.get("QMC_BUILD")):
        if d and os.path.isfile(os.path.join(d, name)):
            return os.path.join(d, name)
    p = shutil.which(name)
    if p:
        return p
    for d in (sysconfig.get_path("scripts"), os.path.dirname(sys.executable)):
        if d and os.path.isfile(os.path.join(d, name)):
            return os.path.join(d, name)
    raise FileNotFoundError(f"{name} not found: pip install the package, put its programs on PATH, or set QMC_BIN_DIR")


def _fmt(v) -> str:
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, (list, tuple, np.ndarray)):
        return ",".join(_fmt(x) for x in np.ravel(v).tolist())
    if isinstance(v, float):
        return repr(v)
    return str(v)


@dataclass
class Result:
    """One run folder, read back. `mean[name]` and `error[name]` are arrays over the temperatures `T` (one row of
    thermo.csv per temperature); `flags[k]` are the warnings of temperature k (e.g. no-plateau:E); `manifest` is the
    run's provenance record (build, seeds, every option)."""
    folder: pathlib.Path
    T: np.ndarray
    mean: dict = field(default_factory=dict)
    error: dict = field(default_factory=dict)
    flags: list = field(default_factory=list)
    manifest: dict = field(default_factory=dict)

    def __getitem__(self, name: str):
        """(mean, error) arrays of one observable."""
        return self.mean[name], self.error.get(name, np.full_like(self.mean[name], np.nan))

    def __contains__(self, name: str) -> bool:
        return name in self.mean

    @property
    def names(self) -> list:
        return list(self.mean)

    def table(self, *names: str) -> str:
        """Plain-text table 'T  name = mean +- error ...' of the given observables (default E and C if present)."""
        names = names or tuple(k for k in ("E", "C") if k in self.mean)
        rows = []
        for k, t in enumerate(self.T):
            cells = [f"{n} = {self.mean[n][k]:.8g} +- {self.error.get(n, [np.nan] * len(self.T))[k]:.2g}" for n in names]
            fl = f"  [{self.flags[k]}]" if k < len(self.flags) and self.flags[k] else ""
            rows.append(f"T = {t:<10.6g} " + "   ".join(cells) + fl)
        return "\n".join(rows)


def read_thermo(folder) -> Result:
    """Read thermo.csv (qmc-sse, qmc-worm, qmc-tfim) or summary.csv (qmc-ice) of a run folder into a Result."""
    folder = pathlib.Path(folder)
    man = json.loads((folder / "manifest.json").read_text()) if (folder / "manifest.json").exists() else {}
    th = folder / "thermo.csv"
    if th.exists():
        rows = list(csv.DictReader(th.open()))
        num = lambda s: float(s) if s not in ("", "null", "nan") else np.nan   # noqa: E731
        cols = [c for c in (rows[0].keys() if rows else []) if c not in ("T", "flags")]
        mean = {c: np.array([num(r[c]) for r in rows]) for c in cols if not (c.startswith("d") and c[1:] in cols)}
        err = {c[1:]: np.array([num(r[c]) for r in rows]) for c in cols if c.startswith("d") and c[1:] in cols}
        return Result(folder, np.array([num(r["T"]) for r in rows]), mean, err, [r.get("flags", "") for r in rows], man)
    rows = list(csv.DictReader((folder / "summary.csv").open()))
    return Result(folder, np.array([np.nan]), {r["observable"]: np.array([float(r["mean"])]) for r in rows},
                  {r["observable"]: np.array([float(r["error"])]) for r in rows}, [";".join(r["flags"] for r in rows)], man)


def run_program(program: str, out, *, quiet: bool = True, **options) -> Result:
    """Run one qmc-* program with key=value options into the new run folder `out` and read it back."""
    if program not in PROGRAMS:
        raise ValueError(f"unknown program {program!r}; one of {', '.join(PROGRAMS)}")
    args = [find_program(program), f"out={os.fspath(out)}"] + [f"{k}={_fmt(v)}" for k, v in options.items()]
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0:
        lines = (r.stderr.strip() or r.stdout.strip()).splitlines()
        if r.returncode == 3:      # qmc-gsse refused the model: every reason
            raise RuntimeError(r.stderr.strip())
        raise RuntimeError(f"{program} failed (exit {r.returncode}): {lines[-1] if lines else '(no message)'}")
    if not quiet:
        print(r.stdout, end="")
    return read_thermo(out)


def run_sse(out, *, model: str = "xxz", cluster: str = "chain:L=16", T=None, sweeps: int = 100000, therm: int = 10000,
            seed: int = 1, **options) -> Result:
    """Directed-loop SSE (qmc-sse) for U(1) XXZ models.

    model="xxz": H = Jz sum S^z S^z + Jxy sum (S^x S^x + S^y S^y) - h sum S^z on neighbour shell `shell` of the
    cluster (Jz, Jxy, h, shell); model="pyrochlore": H = Jzz sum S^z S^z - Jpm sum (S+S- + h.c.) - h sum S^z.
    T: temperatures (list, in the model's energy unit; or Tmin, Tmax, nT). Returns E, C, chiu, ... per site with
    error bars (see `qmc-sse --help` and docs/sse_xxz.md)."""
    return run_program("qmc-sse", out, **_drop_none(dict(model=model, cluster=cluster, T=T, sweeps=sweeps, therm=therm,
                                                         seed=seed, **options)))


def run_worm(out, *, model: str = "pyrochlore", cluster: str = "pyrochlore:L=1", T=None, sweeps: int = 10000,
             therm: int = 1000, seed: int = 1, **options) -> Result:
    """Continuous-time worm (qmc-worm): the models of run_sse plus a transverse field lam (- lam sum (S+ + S-)), and
    pyrochlore hexagon moves (hex=<rate>). Drivers: independent temperatures (default), anneal=True or pt=True
    (replica exchange). Returns E, C, X, the Green's functions G<a>_<b> (and Gs, Gc, chiE, chi111 for the pyrochlore)
    with error bars (see `qmc-worm --help` and docs/worm.md)."""
    return run_program("qmc-worm", out, **_drop_none(dict(model=model, cluster=cluster, T=T, sweeps=sweeps, therm=therm,
                                                          seed=seed, **options)))


def run_tfim(out, *, cluster: str = "pyrochlore:L=1", T=None, sweeps: int = 10000, therm: int = 2000, seed: int = 1,
             **options) -> Result:
    """SSE for transverse-field Ising models (qmc-tfim): H = Jzz sum S^z S^z - h sum (n.z_i) S^z_i - sum Delta_i S^x_i
    with Delta_i fixed (dist=delta, value=...) or random (dist=halflorentz, box, ...); on the pyrochlore optionally
    further-neighbour S^z S^z couplings J2, J3a, J3b. Returns E, C, M, dMdT, ... with error bars (see
    `qmc-tfim --help` and docs/sse_ising.md)."""
    return run_program("qmc-tfim", out, **_drop_none(dict(cluster=cluster, T=T, sweeps=sweeps, therm=therm, seed=seed,
                                                          **options)))


def run_ice(out, *, cluster: str = "pyrochlore:L=1", sweeps: int = 1000, therm: int = 100, seed: int = 1,
            **options) -> Result:
    """Classical sampling of the pyrochlore ice manifold (qmc-ice); results from summary.csv."""
    return run_program("qmc-ice", out, **_drop_none(dict(cluster=cluster, sweeps=sweeps, therm=therm, seed=seed, **options)))


def _drop_none(d: dict) -> dict:
    return {k: v for k, v in d.items() if v is not None}
