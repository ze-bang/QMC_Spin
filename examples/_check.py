"""Shared printing and pass/fail rule of the examples: |QMC - exact| / error < 4 for every value."""
import sys

import numpy as np


def compare(rows, zmax=4.0):
    """rows: (label, qmc mean, qmc error, exact). Prints a table, returns True if every |z| < zmax."""
    ok = True
    print(f"{'quantity':<28} {'QMC':>24} {'exact':>14} {'z':>6}")
    for label, m, e, x in rows:
        z = (m - x) / e if e > 0 else np.inf
        ok &= bool(abs(z) < zmax)
        print(f"{label:<28} {m:>14.8f} +- {e:<7.2g} {x:>14.8f} {z:>6.2f}")
    print("agreement:", "yes (every |z| < %g)" % zmax if ok else "NO")
    return ok


def finish(ok):
    sys.exit(0 if ok else 1)
