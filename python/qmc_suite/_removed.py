"""Public names removed in 2.0.0. Looking one up raises an ImportError that names what to use instead. (Python turns an
AttributeError raised by a module's __getattr__ into its generic "cannot import name", without the replacement.)"""

_RUN_ICE = 'run_program("qmc-ice", out, cluster=..., sweeps=..., therm=..., seed=...)'
REPLACED = {
    "qmc_suite.run_ice": _RUN_ICE,
    "qmc_suite.api.run_ice": _RUN_ICE,
    "qmc_suite.min_image_displacements":
        "bond_displacements(cluster, shell) for xxz(cluster, shell, ...), pyrochlore_bond_displacements(cluster) for "
        "pyrochlore_xxz(cluster, ...), or Cluster.min_image(x_j - x_i) for each hop (i, j) of another model",
    "qmc_suite.spinmodel.site_permutation":
        "nothing: lattice_document(spec) numbers the sites as Cluster.named(spec) does, and qmc-gsse runs in the "
        "spin_model file's own site order; to match other positions, compare Cluster.min_image(p - x) with "
        "model.geometry['positions'] and Cluster.pos",
}


def module_getattr(module):
    """The __getattr__ of `module`: refuses its removed names with their replacement."""
    def __getattr__(name):
        if (use := REPLACED.get(f"{module}.{name}")) is not None:
            raise ImportError(f"{module}.{name} was removed in qmc_suite 2.0.0; use {use}")
        raise AttributeError(f"module {module!r} has no attribute {name!r}")
    return __getattr__
