#!/usr/bin/env python3
"""Benchmarks of the qmc-* programs at fixed seeds and sizes.

    python benchmarks/bench.py cases   [--build LABEL=BINDIR ...] [--repeat 3] [--only NAME,...] [--out FILE.jsonl]
    python benchmarks/bench.py scaling [--build LABEL=BINDIR] [--cores 1,2,4,...] [--out FILE.jsonl]
    python benchmarks/bench.py report FILE.jsonl ...      # markdown tables (before/after ratios if two builds)

`cases` runs every engine on one core: SSE for XXZ models (square-lattice Heisenberg at beta = L, pyrochlore XXZ),
SSE for transverse-field Ising models (chain, pyrochlore), the worm (pyrochlore, with and without hexagon moves).
It reports, per case,
  updates/s  : SSE: operator-string length <n> x sweeps / wall time; worm: worm updates (steps x sweeps) / wall time;
  s/sample   : wall time per independent sample of E, (wall / sweeps) x 2 tau_int(E) (tau_int in sweeps);
  peak MiB   : peak resident memory of the program.
With several --build entries (e.g. before=old/bin after=new/bin) the runs alternate between builds and the report
gives each case's time relative to the first build (median over repeats of the ratio within a repeat), so slow drifts
of the machine cancel. `scaling` measures how runs use cores: one program with threads = p over p temperatures
(fixed work per thread), p independent runs at once through `qmc batch` style process parallelism, and replica
exchange over 16 and 64 replicas; it reports the speed-up per core and the CPU efficiency (CPU time / (wall time x
cores)). `--kinds` picks among threads, processes and pt.
Programs come from --build directories, else from PATH (pip install). Run folders go to a temporary directory that
is deleted afterwards. Use a quiet machine (or a cluster job) and report the CPU model with the numbers.
"""
import argparse
import csv
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

# name: (program, options). Sizes are fixed; seeds are fixed; every run is one core unless the options say otherwise.
CASES = {
    "sse_heis_square_L16": ("qmc-sse", dict(model="xxz", cluster="square:L=16", Jz=1, Jxy=1, T=1 / 16,
                                            therm=2000, sweeps=20000, bin=100)),
    "sse_heis_square_L32": ("qmc-sse", dict(model="xxz", cluster="square:L=32", Jz=1, Jxy=1, T=1 / 32,
                                            therm=500, sweeps=5000, bin=50)),
    "sse_pyro_L2": ("qmc-sse", dict(model="pyrochlore", cluster="pyrochlore:L=2", Jzz=1, Jpm=0.04, T=0.1,
                                    therm=2000, sweeps=20000, bin=100)),
    "sse_pyro_L3": ("qmc-sse", dict(model="pyrochlore", cluster="pyrochlore:L=3", Jzz=1, Jpm=0.04, T=0.1,
                                    therm=1000, sweeps=6000, bin=50)),
    "tfim_chain_L256": ("qmc-tfim", dict(cluster="chain:L=256", Jzz=1, dist="delta", value=1.0, T=0.05, pt=0,
                                         therm=2000, sweeps=20000, bin=100)),
    "tfim_pyro_L2": ("qmc-tfim", dict(cluster="pyrochlore:L=2", Jzz=1, h=0.5, dist="delta", value=0.5, T=0.1, pt=0,
                                      therm=2000, sweeps=20000, bin=100)),
    "worm_pyro_L2": ("qmc-worm", dict(model="pyrochlore", cluster="pyrochlore:L=2", Jzz=1, Jpm=0.04, T=0.1,
                                      therm=5000, sweeps=100000, bin=500)),
    "worm_pyro_L2_hex": ("qmc-worm", dict(model="pyrochlore", cluster="pyrochlore:L=2", Jzz=1, Jpm=0.04, T=0.1,
                                          hex=0.3, therm=5000, sweeps=100000, bin=500)),
    "worm_pyro_L3": ("qmc-worm", dict(model="pyrochlore", cluster="pyrochlore:L=3", Jzz=1, Jpm=0.04, T=0.1,
                                      therm=2000, sweeps=30000, bin=150)),
    "worm_pyro_L3_hex": ("qmc-worm", dict(model="pyrochlore", cluster="pyrochlore:L=3", Jzz=1, Jpm=0.04, T=0.1,
                                          hex=0.3, therm=2000, sweeps=30000, bin=150)),
}
TAU_KEY = {"qmc-sse": "E", "qmc-tfim": "E", "qmc-worm": "eZ"}      # summary.csv observable of slot 0


def fmt(v):
    if isinstance(v, float):
        return repr(v)
    return str(v)


def program_path(bindir, prog):
    if bindir:
        return os.path.join(bindir, prog)
    p = shutil.which(prog)
    if not p:
        sys.exit(f"{prog} not found: pass --build LABEL=DIR or put the programs on PATH")
    return p


def run_once(exe, opts, tmp, wrap=()):
    """Run one program (optionally under a wrapper command such as perf); returns wall s, CPU s, peak RSS MiB and the
    run folder (caller deletes it)."""
    out = tempfile.mkdtemp(dir=tmp)
    os.rmdir(out)
    args = list(wrap) + [exe, f"out={out}", "allow_dirty=1", "seed=1"] + [f"{k}={fmt(v)}" for k, v in opts.items()]
    with tempfile.TemporaryFile(dir=tmp) as errf:
        t0 = time.perf_counter()
        p = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=errf)
        _, status, ru = os.wait4(p.pid, 0)
        wall = time.perf_counter() - t0
        errf.seek(0)
        err = errf.read().decode(errors="replace")
    if os.waitstatus_to_exitcode(status) != 0:
        raise RuntimeError(f"{' '.join(args)}: {err.strip()}")
    rss = ru.ru_maxrss / (1024 * 1024 if sys.platform == "darwin" else 1024)
    return wall, ru.ru_utime + ru.ru_stime, rss, out


def read_case(prog, opts, out):
    """<n> (SSE), tau_int(E) in sweeps, sweeps done."""
    th = list(csv.DictReader(open(os.path.join(out, "thermo.csv"))))
    summ = {(r["slot"], r["observable"]): r for r in csv.DictReader(open(os.path.join(out, "summary.csv")))}
    n = float(th[0]["n"]) if "n" in th[0] else float("nan")
    tau = float(summ.get(("0", TAU_KEY[prog]), {}).get("tau_int", "nan") or "nan")
    return n, tau


def machine():
    cpu = platform.processor() or platform.machine()
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"cpu": cpu, "host": platform.node(), "python": platform.python_version(), "system": platform.system()}


def build_line(exe):
    r = subprocess.run([exe, "--version"], capture_output=True, text=True)
    return r.stdout.strip()


def cmd_cases(a):
    builds = a.build or [f"installed="]
    names = [n for n in CASES if not a.only or n in a.only.split(",")]
    tmp = tempfile.mkdtemp(prefix="qmc-bench-")
    rows = []
    try:
        info = {lab: {p: build_line(program_path(d, p)) for p in ("qmc-sse", "qmc-tfim", "qmc-worm")}
                for lab, d in (b.split("=", 1) for b in builds)}
        for rep in range(a.repeat):
            for name in names:
                prog, opts = CASES[name]
                for lab, d in (b.split("=", 1) for b in (builds if rep % 2 == 0 else builds[::-1])):
                    wrap = a.wrap.replace("{case}", name).replace("{build}", lab).split() if a.wrap else ()
                    wall, cpu, rss, out = run_once(program_path(d, prog), opts, tmp, wrap)
                    n, tau = read_case(prog, opts, out)
                    shutil.rmtree(out)
                    total = opts["therm"] + opts["sweeps"]
                    if prog == "qmc-worm":
                        nsite = 16 * int(opts["cluster"].split("L=")[1]) ** 3
                        upd = nsite * total / wall
                    else:
                        upd = n * total / wall
                    row = {"case": name, "build": lab, "repeat": rep, "program": prog, "wall_s": wall, "cpu_s": cpu,
                           "peak_MiB": rss, "n_mean": n, "tau_int_E": tau, "sweeps_total": total,
                           "updates_per_s": upd, "s_per_sample": wall / total * max(2 * tau, 1.0),
                           "build_line": info[lab][prog], **machine()}
                    rows.append(row)
                    print(f"{name:<22} {lab:<10} rep {rep}: {wall:8.2f} s  {upd:10.4g} upd/s  tau {tau:7.3g}  "
                          f"{rss:7.1f} MiB", flush=True)
                    if a.out:
                        with open(a.out, "a") as f:
                            f.write(json.dumps(row) + "\n")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return rows


SCALE_SSE = dict(model="xxz", cluster="square:L=16", Jz=1, Jxy=1, therm=2000, sweeps=20000, bin=100)
SCALE_WORM = dict(model="pyrochlore", cluster="pyrochlore:L=3", Jzz=1, Jpm=0.04, therm=10000, sweeps=100000, bin=500)
# OpenMP binding variables pin every program to the first core it may use: the processes test runs without them (as
# `qmc batch` does), the thread tests with what the caller set
BINDING_VARS = ("OMP_PROC_BIND", "OMP_PLACES", "GOMP_CPU_AFFINITY", "KMP_AFFINITY")


def temps(p, T=0.1):
    """p temperatures that differ by 1e-6 relative: the same work in every thread."""
    return [T * (1 + 1e-6 * k) for k in range(p)]


def cmd_scaling(a):
    lab, d = (a.build or ["installed="])[0].split("=", 1)
    cores = [int(c) for c in a.cores.split(",")]
    tmp = tempfile.mkdtemp(prefix="qmc-scale-")
    rows = []

    def record(kind, p, wall, cpu, base, extra=None):
        row = {"kind": kind, "cores": p, "wall_s": wall, "cpu_s": cpu, "speedup": base * p / wall if base else 1.0,
               "efficiency": base / wall if base else 1.0, "cpu_efficiency": cpu / (wall * p), "build": lab,
               **(extra or {}), **machine()}
        rows.append(row)
        print(f"{kind:<26} p = {p:4d}: {wall:8.2f} s  parallel efficiency {row['efficiency']:.3f}  CPU efficiency "
              f"{row['cpu_efficiency']:.3f}", flush=True)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(row) + "\n")

    kinds = set(a.kinds.split(","))
    try:
        for prog, base_opts, kind in (("qmc-sse", SCALE_SSE, "threads_over_T_sse"),
                                      ("qmc-worm", SCALE_WORM, "threads_over_T_worm")):
            if "threads" not in kinds:
                break
            base = None
            for p in cores:
                opts = dict(base_opts, T=",".join(repr(t) for t in temps(p)), threads=p)
                wall, cpu, _, out = run_once(program_path(d, prog), opts, tmp)
                shutil.rmtree(out)
                base = base or wall
                record(kind, p, wall, cpu, base)
        base = None
        env = {k: v for k, v in os.environ.items() if k not in BINDING_VARS}
        for p in cores if "processes" in kinds else []:   # p independent single-thread runs at once (qmc batch)
            exe = program_path(d, "qmc-sse")
            t0 = time.perf_counter()
            procs, outs = [], []
            for s in range(p):
                out = os.path.join(tmp, f"b{p}_{s}")
                outs.append(out)
                args = [exe, f"out={out}", "allow_dirty=1", f"seed={s + 1}", "T=0.1", "threads=1"] + \
                       [f"{k}={fmt(v)}" for k, v in SCALE_SSE.items()]
                procs.append(subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env))
            cpu = 0.0
            for pr in procs:
                _, _, ru = os.wait4(pr.pid, 0)
                cpu += ru.ru_utime + ru.ru_stime
            wall = time.perf_counter() - t0
            for o in outs:
                shutil.rmtree(o, ignore_errors=True)
            base = base or wall
            record("processes_sse_seeds", p, wall, cpu, base)
        for R in (16, 64):                                 # replica exchange: R threads vs the same ladder on 1
            if R > max(cores) or "pt" not in kinds:
                continue
            opts = dict(SCALE_WORM, cluster="pyrochlore:L=2", Tmin=0.02, Tmax=0.5, nT=R, pt=1, therm=1000,
                        sweeps=10000)
            w1, _, _, out = run_once(program_path(d, "qmc-worm"), dict(opts, threads=1), tmp)
            shutil.rmtree(out)
            wall, cpu, _, out = run_once(program_path(d, "qmc-worm"), dict(opts, threads=R), tmp)
            shutil.rmtree(out)
            record(f"pt_worm_{R}_replicas", R, wall, cpu, w1 / R)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return rows


def paired_ratio(rows, case, b, ref):
    """Median over repeats of wall(b) / wall(ref) within the same repeat (the runs of one repeat are interleaved, so
    slow drifts of the machine cancel)."""
    w = {(r["build"], r["repeat"]): r["wall_s"] for r in rows if r["case"] == case}
    reps = sorted({k[1] for k in w if (b, k[1]) in w and (ref, k[1]) in w})
    return statistics.median(w[(b, r)] / w[(ref, r)] for r in reps) if reps else float("nan")


def cmd_report(files):
    rows = [json.loads(l) for f in files for l in open(f) if l.strip()]
    cases = [r for r in rows if "case" in r]
    scal = [r for r in rows if "kind" in r]
    if cases:
        builds = list(dict.fromkeys(r["build"] for r in cases))
        print(f"CPU: {cases[0]['cpu']}  |  builds: " + "; ".join(
            f"{b}: {next(r['build_line'] for r in cases if r['build'] == b)}" for b in builds) + "\n")
        head = "| case | " + " | ".join(f"{b} wall s | {b} updates/s | {b} s/sample | {b} peak MiB" for b in builds)
        head += "".join(f" | {b}/{builds[0]} time" for b in builds[1:]) + " |"
        print(head + "\n|" + "---|" * (head.count("|") - 1))
        for name in dict.fromkeys(r["case"] for r in cases):
            med = {}
            line = f"| {name} |"
            for b in builds:
                rs = [r for r in cases if r["case"] == name and r["build"] == b]
                w = statistics.median(r["wall_s"] for r in rs)
                med[b] = w
                u = statistics.median(r["updates_per_s"] for r in rs)
                s = statistics.median(r["s_per_sample"] for r in rs)
                m = max(r["peak_MiB"] for r in rs)
                line += f" {w:.2f} | {u:.3g} | {s:.3g} | {m:.0f} |"
            line += "".join(f" {paired_ratio(cases, name, b, builds[0]):.3f} |" for b in builds[1:])
            print(line)
    if scal:
        print("\n| kind | build | cores | wall s | parallel efficiency | CPU efficiency |\n|---|---|---|---|---|---|")
        for r in scal:
            print(f"| {r['kind']} | {r['build']} | {r['cores']} | {r['wall_s']:.1f} | {r['efficiency']:.3f} | "
                  f"{r['cpu_efficiency']:.3f} |")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cases")
    c.add_argument("--build", action="append", help="LABEL=DIR holding the qmc-* programs (repeat to compare)")
    c.add_argument("--repeat", type=int, default=3)
    c.add_argument("--only", default="")
    c.add_argument("--out", default="")
    c.add_argument("--wrap", default="", help="command prefix for every run, e.g. 'perf stat -o {case}.txt --' "
                   "({case} and {build} are replaced); timings then include the wrapper")
    s = sub.add_parser("scaling")
    s.add_argument("--build", action="append")
    s.add_argument("--cores", default="1,2,4,8")
    s.add_argument("--out", default="")
    s.add_argument("--kinds", default="threads,processes,pt", help="any of threads, processes, pt")
    r = sub.add_parser("report")
    r.add_argument("files", nargs="+")
    a = p.parse_args(argv)
    if a.cmd == "cases":
        cmd_cases(a)
    elif a.cmd == "scaling":
        cmd_scaling(a)
    else:
        cmd_report(a.files)


if __name__ == "__main__":
    main()
