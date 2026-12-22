"""Green's-function Monte Carlo: continuous-time walkers, fixed-M reconfiguration, the
Calandra-Sorella L window, lattice fixed node with gamma and separate node/importance guides, forward walking, the
guide protocol and adapters, chunked evaluation under a memory budget, checkpoint/restart. Python/JAX (float64).

    from qmc_suite import Cluster, gfmc
    cl = Cluster.named("pyrochlore:N=64")
    p = gfmc.pyrochlore_xxz(cl, Jpm=0.05)
    res = gfmc.run(p, gfmc.MonopolePenalty(gfmc.default_monopole_a(0.05)), "runs/x", walkers=2048, dtau=1.0)

Command line: `qmc gfmc run key=value ...`, `qmc gfmc bracket ...`, `qmc gfmc plan ...` (docs/gfmc.md).
"""
import importlib.util

from .guides import (Guide, Uniform, HexJastrow, MonopolePenalty, LoopJastrow, SignRule, Combined, Product,
                     CallableGuide, TabulatedGuide, default_monopole_a)
from .models import Problem, from_model, pyrochlore_xxz, chain_heisenberg, ring_model, bulk_model
from .estimators import estimate, energy_table, ForwardWalker
from .run import run, dry_run, initial_walkers
from .bracket import bracket, bracket_from_runs

__all__ = ["Guide", "Uniform", "HexJastrow", "MonopolePenalty", "LoopJastrow", "SignRule", "Combined", "Product",
           "CallableGuide", "TabulatedGuide", "default_monopole_a", "Problem", "from_model", "pyrochlore_xxz",
           "chain_heisenberg", "ring_model", "bulk_model", "estimate", "energy_table", "ForwardWalker", "run",
           "dry_run", "initial_walkers", "bracket", "bracket_from_runs"]

# The bulk model's series couplings (bulk_series_couplings(x, f), `model=bulk x= f=`) are not part of the release:
# a development tree that has the private module offers them.
if importlib.util.find_spec(f"{__name__}._series_private") is not None:
    from ._series_private import bulk_series_couplings  # noqa: E402,F401
    __all__.append("bulk_series_couplings")
