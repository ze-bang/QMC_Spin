"""JAX set-up for the GFMC engine: float64 everywhere, and an explicit device choice that never falls back silently.

Why: JAX prints a warning and runs on the CPU when the GPU is broken, and jobs then run 50x slower without anyone
noticing. Here `device="gpu"` raises if JAX has no GPU, and the
platform actually used is recorded in every run manifest.
"""
import os

_STATE = {"jax": None}


def jax_module():
    """Import jax with x64 enabled (once)."""
    if _STATE["jax"] is None:
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        import jax
        jax.config.update("jax_enable_x64", True)
        _STATE["jax"] = jax
    return _STATE["jax"]


def select_device(device: str = "auto"):
    """'cpu', 'gpu' or 'auto'. Returns the jax Device to use. 'gpu' raises RuntimeError when JAX has no GPU (never a
    silent fallback to the CPU); 'auto' takes JAX's default device."""
    if device not in ("auto", "cpu", "gpu"):
        raise ValueError(f"device must be auto, cpu or gpu, not {device!r}")
    jax = jax_module()
    if device == "cpu":
        return jax.devices("cpu")[0]
    if device == "gpu":
        try:
            gpus = jax.devices("gpu")
        except RuntimeError:
            gpus = []
        if not gpus:
            raise RuntimeError("device=gpu was asked for but JAX sees no GPU (jax.devices() = "
                               f"{[d.platform for d in jax.devices()]}); refusing to fall back to the CPU")
        return gpus[0]
    return jax.devices()[0]


def versions() -> dict:
    jax = jax_module()
    import numpy
    out = {"jax": jax.__version__, "numpy": numpy.__version__}
    try:
        import jaxlib
        out["jaxlib"] = jaxlib.__version__
    except ImportError:  # pragma: no cover
        pass
    return out
