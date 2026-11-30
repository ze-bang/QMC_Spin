# Benchmark results

Timings of the release 0.1.0 against the development version it was made from ("before": the same engine code
before the release work), measured with `benchmarks/bench.py` (fixed seeds and sizes; definitions in its docstring).

**Machine.** One compute node, 2 x AMD EPYC 9655 (192 cores, one hardware thread per core), Linux, GCC 12.3.1,
CMake 3.31, Python 3.11. **Builds:** Release, `-O3 -march=x86-64-v3` (what the default `QMC_ARCH=auto` gives on CPUs
with AVX2 and FMA, and the flags of every earlier validation); *portable* = `QMC_ARCH=none` (`-O3` only); *LTO* =
`QMC_LTO=ON` (adds `-flto`). OpenMP binding variables unset.

## One core: every engine

Five repeats, the builds interleaved within each repeat; wall times are medians, ratios are medians of the ratios
within a repeat (so slow drifts of the machine cancel).

| case | before: wall s | 0.1.0: wall s | updates/s | s per independent sample | peak MiB | 0.1.0 / before | portable / before | LTO / before |
|---|---|---|---|---|---|---|---|---|
| SSE, Heisenberg square L = 16, beta = 16 | 10.37 | 10.43 | 1.18e7 | 1.45e-3 | 16 | 1.001 | 1.028 | 1.018 |
| SSE, Heisenberg square L = 32, beta = 32 | 29.77 | 29.75 | 8.29e6 | 1.94e-2 | 21 | 1.001 | 1.028 | 1.016 |
| SSE, pyrochlore XXZ L = 2 (128 sites) | 9.17 | 9.11 | 1.55e7 | 1.16e-2 | 16 | 0.996 | 1.013 | 1.016 |
| SSE, pyrochlore XXZ L = 3 (432 sites) | 9.96 | 9.98 | 1.52e7 | 6.27e-2 | 19 | 0.997 | 0.999 | 1.022 |
| transverse-field Ising SSE, chain L = 256 | 15.83 | 15.59 | 9.26e6 | 2.30e-3 | 16 | 0.989 | 0.991 | 1.007 |
| transverse-field Ising SSE, pyrochlore L = 2 | 7.63 | 7.55 | 5.22e6 | 1.34e-3 | 16 | 0.991 | 1.012 | 1.003 |
| worm, pyrochlore L = 2 | 1.87 | 1.84 | 7.30e6 | 5.26e-5 | 16 | 1.003 | 1.018 | 0.959 |
| worm, pyrochlore L = 2, hexagon moves | 2.10 | 2.12 | 6.35e6 | 6.43e-5 | 16 | 1.010 | 1.005 | 0.984 |
| worm, pyrochlore L = 3 | 1.95 | 1.88 | 7.36e6 | 2.04e-4 | 16 | 0.952 | 0.996 | 0.940 |
| worm, pyrochlore L = 3, hexagon moves | 2.18 | 2.18 | 6.35e6 | 3.16e-4 | 16 | 1.013 | 1.019 | 0.975 |

Per engine (geometric mean of its cases), 0.1.0 / before: qmc-sse 0.999, qmc-tfim 0.990, qmc-worm 0.994. The
single-core speed is unchanged within the noise of the machine (about 1-3% between repeats).

- *updates/s*: SSE, operator-string length x sweeps / wall time; worm, worm steps x sweeps / wall time.
- *s per independent sample*: (wall time / sweeps) x 2 tau_int(E), with tau_int the integrated autocorrelation time
  of the energy in sweeps.

**Same numbers.** At fixed seeds, 0.1.0 writes byte-identical run folders to the version before (the `checkpoint/`
folder excepted: qmc-worm stores elapsed wall times there) for every engine and driver: SSE XXZ (chain in a field,
pyrochlore with correlations, replica exchange with temperature feedback, threads), transverse-field Ising SSE
(disorder with replica exchange, threads, annealing), worm (hexagon moves, threads, coupling anneal, replica exchange
with feedback, the self-check mode) and qmc-ice. Running the same build twice gives identical folders too. The
portable build (no FMA) and the worm under LTO round differently, so their outputs at a fixed seed differ from the
default build; the tests pass with every build.

**Where the time goes** (perf, one core). SSE XXZ, square L = 16: loop update 38%, measurement 21%, diagonal update
17%, vertex list 17%; 2.15 instructions per cycle, cache misses 0.3% of cache references. Worm, pyrochlore: building
the heat-bath tables 27% plus `expm1` 17%; 2.24 instructions per cycle. Transverse-field Ising SSE: cluster update
25%, line updates 21%, diagonal update 18%, measurement 18%; 1.41 instructions per cycle, 10% of branches
mispredicted. There is no allocation in the inner loops and few cache misses; the hot code is floating-point
arithmetic whose order fixes the random-number path, so 0.1.0 changes no single-core code. Faster variants that change
the path at a fixed seed need their own validation and are left for a later release.

## Many cores

One 192-core node, OpenMP binding variables unset. *Speed-up* = p x (time of one run on one core) / (time of p runs
on p cores): how many single-core runs' worth of work the node does per unit time. *Parallel efficiency* = speed-up /
p. *CPU efficiency* = CPU time / (wall time x p), as `seff` reports it (threads waiting at a barrier count as busy).

**Threads over temperatures** (`threads=p`, p temperatures with the same work each; SSE Heisenberg square L = 16 at
T = 0.1, 22000 sweeps; worm pyrochlore L = 3 at T = 0.1, 110000 sweeps). Before 0.1.0, the temperatures' engines and
random-number generators shared cache lines, so threads slowed each other down; 0.1.0 keeps each temperature's state
on its own cache lines.

| p | SSE before: speed-up | SSE 0.1.0: speed-up (parallel eff.) | worm before: speed-up | worm 0.1.0: speed-up (parallel eff.) |
|---|---|---|---|---|
| 1 | 1.0 | 1.0 (1.00) | 1.0 | 1.0 (1.00) |
| 2 | 1.0 | 1.7 (0.87) | 1.0 | 1.8 (0.91) |
| 4 | 0.9 | 1.7 (0.44) | 1.5 | 3.1 (0.77) |
| 8 | 2.1 | 3.4 (0.42) | 1.3 | 5.7 (0.71) |
| 16 | 3.9 | 6.3 (0.39) | 4.0 | 10.0 (0.62) |
| 32 | 4.4 | 11.3 (0.35) | 4.6 | 17.4 (0.54) |
| 64 | 8.2 | 19.3 (0.30) | 10.7 | 29.1 (0.46) |
| 96 | 10.6 | 14.5 (0.15) | 17.4 | 37.2 (0.39) |
| 192 | 5.3 | 5.6 (0.03) | 27.9 | 50.4 (0.26) |

CPU efficiency 0.91-1.00 up to p = 96 for both engines (0.58 for SSE and 0.87 for the worm at p = 192).

**Replica exchange** (worm, pyrochlore L = 2, 16 or 64 replicas between T = 0.02 and 0.5, 11000 sweeps; parallel
efficiency against the same ladder on one thread): 16 replicas 0.12 before, 0.33 in 0.1.0; 64 replicas 0.08 before,
0.12 in 0.1.0. Replicas synchronise after every sweep, and a sweep of this small system takes about 20 microseconds, so the
synchronisation dominates; larger systems spend proportionally less time in it.

**Independent runs** (p single-thread qmc-sse runs at once, seeds 1 to p; SSE Heisenberg square L = 16, T = 0.1,
22000 sweeps, 5.5 s alone for seed 1):

| p | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 96 | 192 |
|---|---|---|---|---|---|---|---|---|---|
| speed-up | 1.0 | 1.9 | 3.2 | 6.4 | 12.3 | 11.4 | 22.8 | 33.8 | 45.3 |
| CPU efficiency | 1.00 | 0.98 | 0.89 | 0.86 | 0.88 | 0.43 | 0.43 | 0.42 | 0.34 |

`qmc batch -j 192` with 192 such runs (seeds 1-192) finished in 24 s against 5.8 s for one run alone: 46 runs'
worth of work per run time, with 64 of the 192 cores busy on average.

**Why cores go idle: the seeds do unequal work.** The runs are never short of a CPU. On the full node a run waited
for a CPU for at most 0.4 s in all, no two runs shared a core, the clock stayed at 4.5 GHz, the job was never
throttled, and pinning every run to its own core or putting the run folders in memory changed nothing. The idle cores
belong to runs that have finished while the batch waits for its slowest run. qmc-sse adapts the number of directed
loops per sweep during thermalization and keeps the last value for the whole measurement (docs/sse_xxz.md), and that
value differs between seeds. Over seeds 1-192 of this case it was 9 in the median and between 5 and 19 for all but
three seeds, which kept 36, 51 (seed 31) and 78 (seed 134). The run time grows with it, by about 0.245 s per loop on
top of 4.6 s: 5.8 s at 5 loops, 6.7 s at 9, 23.7 s at 78 (one run per core, measured). This accounts for the table:

| seeds | largest loop count (seed) | slowest run of the batch | median run of the batch |
|---|---|---|---|
| 1-16 | 13 (seed 9) | 7.2 s | 6.5 s |
| 1-32 | 51 (seed 31) | 15.6 s | 6.6 s |
| 1-96 | 51 (seed 31) | 15.8 s | 6.5 s |
| 1-192 | 78 (seed 134) | 23.5 s | 8.0 s |

The batch of 192 lasted as long as seed 134 alone (23.7 s). Apart from that, a median run took as long in a batch of
up to 96 as alone, and about 20% longer with all 192 cores in use. Any loop count is correct, because it is fixed while
measuring: the expectation values do not depend on it, only the time per sweep and the autocorrelation time do.

Threads over temperatures meet the same spread. Every temperature has its own random-number stream and so its own
loop count (seed 1: 36 loops per sweep in one of 4 equal temperatures against 6 to 8 in the others; the largest of 16
and of 64 temperatures 36 and 37 against a median of 8 and 9), and the threads synchronise after every sweep, so the
program runs at the pace of its heaviest temperature: 4 equal temperatures took 12.7 s against 5.6 s for one. Beyond
64 threads the time grows faster than this explains (96 threads 36 s and 192 threads 203 s, against 18.5 s at 64),
from the per-sweep synchronisation of that many threads.

**Known limits of 0.1.0.**
- A batch with as many qmc-sse runs as cores ends with most cores idle while its slowest runs finish. Give
  `qmc batch` several runs per core (a core that finishes starts the next run), or use a job array, where every run is
  its own job. `loops.csv` in each run folder shows the loop count (`nloops`).
- Threads over temperatures run at the pace of the heaviest temperature in every sweep. Use them for replica
  exchange (which needs them), keep them at 64 or fewer per program, and run independent temperatures as separate
  runs (`qmc batch --vary T=...`).
- Setting the loop count from an average over the thermalization instead of its last value would even out the run
  times; it changes the random-number path at a fixed seed and is not part of 0.1.0.

## Reproducing

    python benchmarks/bench.py cases   --build before=<old build dir> --build after=<new build dir> --repeat 5 --out b.jsonl
    python benchmarks/bench.py scaling --build after=<build dir> --cores 1,2,4,8,16,32,64,96,192 --out s.jsonl
    python benchmarks/bench.py report b.jsonl

`bench.py` also runs against the installed programs (no `--build`). Run it on an otherwise idle machine or in a
cluster job that has the whole node, and report the CPU model with the numbers.
