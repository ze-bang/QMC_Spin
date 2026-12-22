"""qmc_suite: quantum Monte Carlo for quantum spin lattice models (the Python side of QMC_Spin).

Engines (C++, called through the `qmc-*` programs or in process):
- directed-loop stochastic series expansion (SSE) for U(1) XXZ models: `run_sse`, `qmc-sse`, `SseXxz`;
- SSE for transverse-field Ising models: `run_tfim`, `qmc-tfim`, `SseIsing`;
- continuous-time worm with transverse-field nodes and pyrochlore hexagon moves: `run_worm`, `qmc-worm`, `Worm`;
- replica exchange in temperature for all three (`pt=1`);
- general directed-loop SSE for any spin_model/1 file (terms on one or two sites, any S, sign-free under a gauge):
  `qmc-gsse`, `SseGeneral`, `qmc_suite.spinmodel` (reader, sign certificate, refusals);
- a classical sampler of the pyrochlore ice manifold: `qmc-ice`, `IceSampler`.
Shared layers: lattices (`Cluster`), models (`Model`, `xxz`, `pyrochlore_xxz`), RNG streams (`Rng`), error analysis
(`qmc_suite.analysis`), exact references (`qmc_suite.exact`, `qmc_suite.tfim`, `qmc_suite.ed`, `qmc_suite.qed`).

The compiled module `_core` is found inside the package (pip install) or in $QMC_CORE_DIR (a CMake build folder's
python/qmc_suite).
"""
import importlib.util
import os
import sys

__version__ = "2.0.0"


def _load_core():
    try:
        from . import _core  # noqa: F401
        return _core
    except ImportError:
        d = os.environ.get("QMC_CORE_DIR")
        if not d:
            raise ImportError("qmc_suite._core not found: pip install the package, or set QMC_CORE_DIR to a build "
                              "folder's python/qmc_suite")
        for f in sorted(os.listdir(d)):
            if f.startswith("_core") and (f.endswith(".so") or f.endswith(".pyd")):
                spec = importlib.util.spec_from_file_location("qmc_suite._core", os.path.join(d, f))
                mod = importlib.util.module_from_spec(spec)
                sys.modules["qmc_suite._core"] = mod
                spec.loader.exec_module(mod)
                return mod
        raise ImportError(f"no _core*.so in QMC_CORE_DIR={d}")


_core = _load_core()
Cluster, Model, IceSampler, Rng = _core.Cluster, _core.Model, _core.IceSampler, _core.Rng
pyrochlore_xxz, xxz = _core.pyrochlore_xxz, _core.xxz
IsingMeasure, IsingTables, SseIsing, DisorderSpec = _core.IsingMeasure, _core.IsingTables, _core.SseIsing, _core.DisorderSpec
draw_disorder, pyrochlore_rtfim, pyrochlore_rtfim_measure = _core.draw_disorder, _core.pyrochlore_rtfim, _core.pyrochlore_rtfim_measure
pyrochlore_local_z, pyrochlore_further_bonds = _core.pyrochlore_local_z, _core.pyrochlore_further_bonds
XxzMeasure, XxzTables, SseXxz = _core.XxzMeasure, _core.XxzTables, _core.SseXxz
find_gauge, xxz_measure = _core.find_gauge, _core.xxz_measure
bond_displacements = _core.bond_displacements
pyrochlore_bond_displacements = _core.pyrochlore_bond_displacements
WormSpec, WormTables, Worm, worm_spec, worm_spec_plain = _core.WormSpec, _core.WormTables, _core.Worm, _core.worm_spec, _core.worm_spec_plain
GModel, GsseTables, SseGeneral, GsseRefusal = _core.GModel, _core.GsseTables, _core.SseGeneral, _core.GsseRefusal
read_spin_model = _core.read_spin_model


def build_info() -> dict:
    """dict(commit, dirty, compiler, flags) of the compiled core."""
    c, d, comp, fl = _core.build_info()
    return {"commit": c, "dirty": d, "compiler": comp, "flags": fl}


def commit() -> str:
    """The commit this installation was built from: ``git describe`` of the source tree at build time (e.g.
    "v1.1-9-gabc1234", with "-dirty" if tracked files were modified; "v<version>-nogit" when built from a tree without
    git history). Recorded in the compiled core, so it works in an installed copy too; the same string as every run
    folder's build stamp."""
    return _core.build_info()[0]


from .api import Result, find_program, read_thermo, run_program, run_sse, run_tfim, run_worm  # noqa: E402,F401
from . import _removed  # noqa: E402

__getattr__ = _removed.module_getattr(__name__)

# Optional compatibility aliases of a development tree (not part of the release).
if importlib.util.find_spec(f"{__name__}._aliases") is not None:
    from . import _aliases  # noqa: E402,F401
