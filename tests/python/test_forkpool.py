"""Forked worker pools (qmc_suite._forkpool.fork_pool). A worker forked while the caller's BLAS or OpenMP thread pool
is active can wait forever for threads that did not survive the fork; fork_pool runs BLAS and OpenMP on one thread while
its pool lives. Checked in a fresh process whose BLAS has been made multithreaded on purpose (the test runner gives
every test file one thread), and no other place in the package starts processes, so every pool gets that cap. The
thread counts are read with threadpoolctl, which does not see Apple's Accelerate: there only their comparison is
skipped."""
import os
import re
import signal
import subprocess
import sys

import pytest

PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "python", "qmc_suite")
STARTS_PROCESSES = re.compile(r"\bmultiprocessing\b|\bos\.fork\b|\bProcessPoolExecutor\b|\bget_context\(")
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "FLEXIBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")

CHILD = """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from threadpoolctl import threadpool_info
from qmc_suite._forkpool import fork_pool


def threads():                                               # 0: threadpoolctl sees no BLAS or OpenMP pool
    return max((i["num_threads"] for i in threadpool_info()), default=0)


a = np.random.default_rng(1).standard_normal((800, 800))
a = a @ a.T                                                  # starts the caller's BLAS thread pool
print("threads before the fork:", threads(), flush=True)


def work(i):
    m = a[:300, :300] + i * np.eye(300)
    w = np.linalg.eigvalsh(m)[:2]
    e = np.sort(sla.eigsh(sp.csr_matrix(m), k=2, which="SA", tol=1e-12)[0])
    return float(np.abs(e - w).max() / np.abs(w).max())


with fork_pool(2) as p:
    print("worst relative difference", max(p.map(work, range(4))), flush=True)
print("threads after the pool:", threads(), flush=True)
"""


@pytest.fixture(scope="module")
def child():
    """Exit status (None: stopped after 120 s) and output of CHILD, run with four threads per BLAS or OpenMP pool."""
    env = {k: v for k, v in os.environ.items() if k not in THREADS}
    env.update({k: "4" for k in THREADS})
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)      # the package this test imports
    proc = subprocess.Popen([sys.executable, "-c", CHILD], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, start_new_session=True)
    try:
        out = proc.communicate(timeout=120)[0]
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)                  # the stalled workers too
        return None, proc.communicate()[0]
    return proc.returncode, out


def test_workers_finish_after_threaded_blas(child):
    status, out = child
    assert status is not None, f"forked workers did not finish within 120 s after a threaded BLAS call:\n{out}"
    assert status == 0, out
    worst = float(re.search(r"worst relative difference (\S+)", out).group(1))
    assert worst < 1e-10, out


def test_thread_cap_ends_with_the_pool(child):
    out = child[1]
    counts = re.findall(r"threads (?:before the fork|after the pool): (\d+)", out)
    assert len(counts) == 2, out
    before, after = map(int, counts)
    if sys.platform == "darwin" and before == after == 0:
        pytest.skip("threadpoolctl sees no BLAS or OpenMP thread pool in this process (it does not support Apple's "
                    "Accelerate), so the thread counts before and after the pool cannot be compared")
    assert before > 1 and after == before, out               # BLAS really was threaded; the cap ends with the pool


def test_every_process_pool_goes_through_fork_pool():
    found = []
    for d, _, files in os.walk(PKG):
        for f in files:
            p = os.path.join(d, f)
            if not f.endswith(".py") or p == os.path.join(PKG, "_forkpool.py"):
                continue
            with open(p) as fh:
                found += [f"{os.path.relpath(p, PKG)}:{i}" for i, line in enumerate(fh, 1)
                          if STARTS_PROCESSES.search(line)]
    assert not found, ("start worker processes only through qmc_suite._forkpool.fork_pool (it runs BLAS and OpenMP on "
                       f"one thread while its workers live, so they cannot hang after the fork); found {found}")
