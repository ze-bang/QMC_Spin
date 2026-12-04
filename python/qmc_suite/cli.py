"""qmc command line.

  qmc sse|worm|tfim|ice key=value ...   run that engine's program (qmc-sse, ...); `qmc sse --help` lists its keys
  qmc batch [-j N] --vary KEY=SPEC ... <engine> key=value ... out=runs/x_{KEY}
                                        many runs of one engine in parallel (seeds, temperatures, sizes, ...)
  qmc analyze RUN...                    binning analysis of each run folder
  qmc combine RUN...                    combine independent seeds (quoted error = seed scatter)
  qmc tfim-average RUN...               disorder average of qmc-tfim runs
  qmc gfmc run|plan|bracket key=value ...
                                        Green's-function Monte Carlo (needs jax; docs/gfmc.md)
  qmc version                           build of the compiled core
"""
import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import analysis, build_info

ENGINES = {"sse": "qmc-sse", "worm": "qmc-worm", "tfim": "qmc-tfim", "ice": "qmc-ice"}


def _vary_values(spec: str) -> list:
    """'1..16' -> 1, 2, ..., 16 (inclusive); 'a/b/c' -> a, b, c."""
    if ".." in spec and "/" not in spec:
        a, b = spec.split("..", 1)
        if a.strip().lstrip("-").isdigit() and b.strip().lstrip("-").isdigit():
            return [str(i) for i in range(int(a), int(b) + 1)]
    return [v for v in spec.split("/") if v != ""]


def batch_plan(engine: str, options: list, vary: list) -> list:
    """The argument lists of a batch: the cartesian product of the --vary values, with {KEY} in any option value
    replaced by that run's value. Refuses a plan whose runs would share an out folder."""
    keys, values = [], []
    for v in vary:
        if "=" not in v:
            raise ValueError(f"--vary {v}: expected KEY=SPEC")
        k, spec = v.split("=", 1)
        keys.append(k)
        values.append(_vary_values(spec))
    fixed = {o.split("=", 1)[0] for o in options}
    both = sorted(fixed & set(keys))
    if both:
        raise ValueError(f"{', '.join(both)} given both as an option and in --vary")
    runs = []
    for combo in itertools.product(*values) if keys else [()]:
        sub = dict(zip(keys, combo))
        try:
            args = [o.format(**sub) if "{" in o else o for o in options]
        except (KeyError, IndexError, ValueError) as e:
            raise ValueError(f"a {{...}} placeholder in the options is not a --vary key ({e})") from None
        given = {o.split("=", 1)[0] for o in args}
        args += [f"{k}={x}" for k, x in sub.items()]
        if "threads" not in given and engine != "qmc-ice":
            args.append("threads=1")
        runs.append(args)
    outs = [next((a.split("=", 1)[1] for a in r if a.startswith("out=")), None) for r in runs]
    if None in outs:
        raise ValueError("every run needs out=<folder>; use {KEY} placeholders, e.g. out=runs/x_s{seed}")
    if len(set(outs)) != len(outs):
        raise ValueError("runs would share an out folder: put a {KEY} placeholder for every --vary key into out=")
    return runs


# OpenMP thread-binding settings. Each qmc-* program is an OpenMP program: with one of these set, it pins its first
# thread to the first core it may use, and every program a batch starts may use the same cores, so all runs of a
# batch would share one core (seen on a 192-core node: 96 runs at once took 110 times as long as one).
BINDING_VARS = ("OMP_PROC_BIND", "OMP_PLACES", "GOMP_CPU_AFFINITY", "KMP_AFFINITY")


def batch_env(env=None) -> dict:
    """The environment for the runs of a batch: `env` (default os.environ) without the OpenMP binding variables."""
    env = dict(os.environ if env is None else env)
    for k in BINDING_VARS:
        env.pop(k, None)
    return env


def run_batch(engine: str, options: list, vary: list, jobs: int, dry_run: bool = False) -> int:
    from .api import find_program
    prog = ENGINES.get(engine, engine)
    if prog not in ENGINES.values():
        raise ValueError(f"unknown engine {engine!r}; one of {', '.join(ENGINES)}")
    runs = batch_plan(prog, options, vary)
    exe = find_program(prog)
    if dry_run:
        for r in runs:
            print(" ".join([prog] + r))
        return 0
    t0 = time.time()
    env = batch_env()
    unbound = [k for k in BINDING_VARS if k in os.environ]

    def one(args):
        r = subprocess.run([exe] + args, capture_output=True, text=True, env=env)
        out = next(a.split("=", 1)[1] for a in args if a.startswith("out="))
        msg = "" if r.returncode == 0 else (r.stderr.strip().splitlines() or ["?"])[-1]
        return out, r.returncode, msg

    failed = 0
    print(f"# batch: {len(runs)} runs of {prog}, {jobs} at a time")
    if unbound:
        print(f"# batch: {', '.join(unbound)} not passed to the runs (they would pin every run to the same core)")
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        for out, rc, msg in ex.map(one, runs):
            failed += rc != 0
            print(f"{'ok  ' if rc == 0 else 'FAIL'} {out}" + (f"  ({msg})" if msg else ""), flush=True)
    print(f"# batch: {len(runs) - failed} of {len(runs)} runs finished in {time.time() - t0:.0f} s")
    return 1 if failed else 0


def default_jobs() -> int:
    for k in ("QMC_JOBS", "SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        if os.environ.get(k, "").isdigit():
            return int(os.environ[k])
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in ENGINES:
        from .api import find_program
        exe = find_program(ENGINES[argv[0]])
        return subprocess.call([exe] + argv[1:])
    if argv and argv[0] == "gfmc":                  # key=value options, parsed by the GFMC module
        from .gfmc.cli import main as gfmc_main
        return gfmc_main(argv[1:])
    p = argparse.ArgumentParser(prog="qmc", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("version")
    b = sub.add_parser("batch", help="many runs of one engine in parallel")
    b.add_argument("-j", "--jobs", type=int, default=None, help="runs at a time (default: the cores this process may "
                   "use, or $SLURM_CPUS_PER_TASK)")
    b.add_argument("--vary", action="append", default=[], metavar="KEY=SPEC",
                   help="KEY=1..16 (integers, inclusive) or KEY=a/b/c; repeat for a product")
    b.add_argument("--dry-run", action="store_true", help="print the runs, start nothing")
    b.add_argument("engine", help="sse | worm | tfim | ice")
    b.add_argument("options", nargs=argparse.REMAINDER, help="key=value options; {KEY} is replaced per run")
    a = sub.add_parser("analyze", help="binning analysis of each run folder")
    a.add_argument("runs", nargs="+")
    c = sub.add_parser("combine", help="combine independent seeds (quoted error = seed scatter)")
    c.add_argument("runs", nargs="+")
    c.add_argument("--json", action="store_true")
    t = sub.add_parser("tfim-average", help="disorder average of qmc-tfim runs (quoted error = realization scatter)")
    t.add_argument("runs", nargs="+")
    t.add_argument("--csv", help="write the table here")
    args = p.parse_args(argv)
    if args.cmd == "batch":
        try:
            return run_batch(args.engine, args.options, args.vary, args.jobs or default_jobs(), args.dry_run)
        except (ValueError, FileNotFoundError) as e:
            print(f"qmc batch: {e}", file=sys.stderr)
            return 2
    if args.cmd == "tfim-average":
        from . import tfim
        try:
            avg = tfim.disorder_average(args.runs)
        except ValueError as e:
            print(f"refusing to average: {e}", file=sys.stderr)
            return 1
        names = [k for k in avg if k + "_scatter" in avg]
        head = ["T"] + [f"{k}{x}" for k in names for x in ("", "_scatter", "_within")]
        rows = [[avg["T"][i]] + [avg[k + x][i] for k in names for x in ("", "_scatter", "_within")]
                for i in range(len(avg["T"]))]
        txt = ",".join(head) + "\n" + "\n".join(",".join(f"{v:.10g}" for v in r) for r in rows) + "\n"
        if args.csv:
            open(args.csv, "w").write(txt)
        print(f"# {avg['n_realizations']} realizations, build {avg['build']}, flags {avg['flags']}, run flags "
              f"{avg['run_flags']}")
        print(txt, end="")
        return 0
    if args.cmd == "version":
        print(json.dumps(build_info()))
        return 0
    data = {r: analysis.read_run(r) for r in args.runs}
    if args.cmd == "analyze":
        for r, d in data.items():
            commit = d["manifest"]["build"]["commit"]
            for k, x in d["bins"].items():
                b = analysis.binning(x)
                fl = [] if b["plateau"] else ["no-plateau"]
                print(analysis.report_line(k, x.mean(), b["error"], "bins", len(x), b["tau_int"], fl, [f"{os.path.basename(r)}@{commit}"]))
        return 0
    commits = {d["manifest"]["build"]["commit"] for d in data.values()}
    if len(commits) > 1:
        print(f"refusing to combine runs from different builds: {sorted(commits)}", file=sys.stderr)
        return 1
    names = list(next(iter(data.values()))["bins"])
    out = {}
    for k in names:
        means = [d["bins"][k].mean() for d in data.values()]
        errs = [analysis.binning(d["bins"][k])["error"] for d in data.values()]
        out[k] = analysis.combine_seeds(means, errs)
        out[k]["build"] = next(iter(commits))
        if not args.json:
            o = out[k]
            print(analysis.report_line(k, o["mean"], o["error"], "seeds", o["n_seeds"], np.nan, o["flags"],
                                       [os.path.basename(r) for r in args.runs]) + f" within-run={o['within_run_error']:.3g}")
    if args.json:
        print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
