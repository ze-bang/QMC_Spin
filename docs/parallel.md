# Using many cores

All engines are single-threaded per Markov chain; parallelism comes from running many chains at once.

- **Many temperatures in one run:** `threads=p` runs p temperatures (independent chains, or the replicas of
  `pt=1`) at once with OpenMP. Output is bit-identical for any p, so p can be chosen freely. With replica exchange the
  replicas synchronise after every sweep, so the slowest (coldest) replica sets the pace: give every thread the same
  number of replicas. Without replica exchange the temperatures still synchronise after every sweep, so independent
  temperatures run better as separate runs (`qmc batch --vary T=...`); keep a program at 64 threads or fewer.
- **Many seeds or parameters:** `qmc batch` starts single-threaded runs and keeps N of them going:

      qmc batch -j 32 --vary seed=1..64 sse model=xxz cluster=square:L=32 T=0.05 sweeps=100000 out=runs/sq32_s{seed}
      qmc combine runs/sq32_s*          # mean over seeds, error from the seed scatter

  `--vary KEY=1..16` (integers) or `KEY=a/b/c` (values) may be repeated (all combinations); every `{KEY}` in an option
  is replaced per run, and `out=` must contain one for each varied key. `-j` defaults to the cores the process may use
  (`$SLURM_CPUS_PER_TASK` inside a Slurm job). `--dry-run` prints the runs.
- **Uneven run times (qmc-sse):** the number of directed loops per sweep is fixed at the end of thermalization and
  can differ between seeds, and the time per sweep grows with it. Up to 0.1.0 it was the last value of a per-sweep
  rule, and in the benchmark of `benchmarks/RESULTS.md` 3 of 192 seeds kept 4 to 9 times the median loop count, so the
  slowest run took 3.5 times as long as the median one. Since then it comes from the mean loop length over the
  thermalization (docs/sse_xxz.md, "Loops and the cutoff"), which should narrow that spread. A batch with exactly as
  many runs as cores still ends with idle cores while its slowest runs finish: give `qmc batch` several runs per core
  (a core that finishes takes the next run), or use a job array. Each run's `loops.csv` shows its loop count
  (`nloops`). The same spread between the temperatures of one program makes it run at the pace of its heaviest
  temperature.
- **On a cluster:** one job with `--cpus-per-task=N` that calls `qmc batch -j $SLURM_CPUS_PER_TASK ...` keeps a node
  busy with one output folder per run. A job array works too (`#SBATCH --array=1-64`, then
  `qmc-sse ... seed=$SLURM_ARRAY_TASK_ID out=runs/x_s$SLURM_ARRAY_TASK_ID`). Each run writes a handful of files;
  on file-count-limited file systems prefer fewer, longer runs.
- **Thread binding:** leave `OMP_PROC_BIND` and `OMP_PLACES` unset when several programs share the cores (a shell
  loop, `xargs -P`, job steps on one allocation). With binding on, every program pins its first thread to the first
  core it may use, so all of them end up on that one core. `qmc batch` removes these variables for its runs and says so.
- **From Python:** `qmc_suite.run_sse` and the other `run_*` functions start the program as a separate process, so
  they can be called from a `concurrent.futures.ThreadPoolExecutor`. The in-process engines (`SseXxz.run`,
  `SseIsing.run`, `Worm.run`) release the GIL while they work, so several of them can run in Python threads at once
  (one engine object and RNG per thread).
- **Worker processes:** functions with a `workers=` or `procs=` argument fork that many worker processes. While the
  workers live, BLAS and OpenMP run one thread in the caller and in every worker: a process forked while a BLAS thread
  pool is active can wait forever for threads it did not inherit, and one thread per worker fits the cores. The limit
  has no effect on Apple's Accelerate, the BLAS of numpy's and scipy's wheels for macOS 14 and later: `threadpoolctl`,
  which sets it, does not support Accelerate. If workers hang there, use one worker (the default of `workers=`): it
  runs in the calling process, without a fork.

Measured scaling (threads over temperatures, parallel processes, replica exchange) is in `benchmarks/RESULTS.md`.
