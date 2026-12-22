"""Pools of forked worker processes: the one place the package starts them."""
import contextlib
import multiprocessing as mp

from threadpoolctl import threadpool_limits


@contextlib.contextmanager
def fork_pool(procs):
    """A multiprocessing Pool of `procs` workers started by fork, so they see the caller's module globals as they were
    at this call. While the pool lives, BLAS and OpenMP run one thread in the caller and in every worker: a process
    forked while a BLAS or OpenMP thread pool is active keeps the pool's bookkeeping but not its threads, and its first
    threaded BLAS call can wait for them forever (seen with an OpenMP-threaded BLAS). One thread per worker also keeps
    `procs` workers from oversubscribing the cores."""
    with threadpool_limits(limits=1), mp.get_context("fork").Pool(procs) as pool:
        yield pool
