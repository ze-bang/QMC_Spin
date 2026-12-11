"""Stage S7: qmc_suite reads ``spin_model/1`` files, the model file every in-house spin code shares (the package
``spin_model``; its docs/spec.md is the format).

    from qmc_suite import spinmodel as smf
    m = smf.load("model.json")                     # lattice or explicit form -> spin_model.Model (any S)
    smf.certificate(m)                             # spin_model's QMC sign certificate + what qmc-gsse needs per bond
    smf.support(m)                                 # which engine claims the model, and why the others refuse it
    smf.support_answer(m)                          # the same per task, as a support/1 document (see below)
    smf.write_explicit(m, "explicit.json")         # the file qmc-gsse reads (spin_model hash in its meta)
    res = smf.run_gsse(m, T=[0.5, 1.0], sweeps=10**5, out="runs/x")    # qmc-gsse on it (qmc_suite.api)

    smf.lattice_document("pyrochlore:L=1")         # a built-in lattice as a spin_model lattice-form document
    smf.to_document(model)                         # a qmc_suite Model (zz, hz, hop, hx, loop) as an explicit document
    smf.to_qmc_model(m)                            # a spin-1/2 file as a qmc_suite Model (qmc-sse, GFMC, ED), or refusal
    smf.certificate_qmc(model, hilbert="ice")      # qmc_suite's own gauges: the pi-flux rule of loop terms on the ice
                                                   # manifold, besides the full-space certificate

Engines (`support()`): ``qmc-gsse`` (general directed-loop SSE: any terms on one or two sites, any S, sign-free under a pi
rotation about local z on some sites) is the engine for spin_model files. ``qmc-sse`` (stage 2) claims the U(1)
spin-1/2 XXZ subset when the file maps onto its term kinds; ``gfmc``, where the installation has ``qmc_suite.gfmc``,
takes any spin-1/2 file that maps onto zz, hz, hop, hx and loop terms (exact when sign-free, a fixed-node upper bound
with a node guide otherwise). Everything else is refused with the reason. ``support_answer()`` gives the same verdicts
per task (ground_state, spectrum, thermodynamics, dynamics, quench, classical_order) in the ``support/1`` format that
spin-model codes share: for each task can or cannot, the engine, the reasons and what an approximate answer gives up.
Command line: ``python -m qmc_suite.spinmodel explicit|certificate|support|support1|lattice ...``.

Where spin_model comes from: an installed ``spin_model`` package (``pip install`` of this package installs it at a
pinned commit), else $SPIN_MODEL_SRC (a spin_model clone), else a copy in ``vendor/spin_model`` if the source tree has
one (its commit in vendor/spin_model/VENDORED.txt). Every result records the spin_model hash and commit.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

FORMAT = "spin_model/1"
S3 = math.sqrt(3.0)


# ---- the spin_model package --------------------------------------------------------------------------------------
def sm():
    """The spin_model package (installed, $SPIN_MODEL_SRC, or the vendored copy of this source tree)."""
    try:
        import spin_model
        return spin_model
    except ImportError:
        pass
    here = Path(__file__).resolve()
    cands = [os.environ.get("SPIN_MODEL_SRC", "")] + [str(p / "vendor" / "spin_model") for p in here.parents[1:4]]
    for c in cands:
        if c and (Path(c) / "spin_model" / "__init__.py").exists():
            if c not in sys.path:
                sys.path.insert(0, c)
            import spin_model
            return spin_model
    raise ImportError("qmc_suite.spinmodel needs the spin_model package: pip install it (github.com/ze-bang/spin_model), "
                      "or set SPIN_MODEL_SRC to a checkout of it")


def provenance() -> dict:
    s = sm()
    return {"spin_model_version": getattr(s, "__version__", "unknown"), "spin_model_commit": s.commit()}


def load(src, cluster=None):
    """A spin_model.Model from a path, JSON text, a dict, or a Model (returned as is). ``cluster`` replaces the cluster of
    a lattice-form document."""
    s = sm()
    if isinstance(src, s.Model):
        return src
    return s.load(src, cluster)


# ---- the explicit form that qmc-gsse reads ---------------------------------------------------------------------------
def explicit_document(src, cluster=None) -> dict:
    """The canonical explicit form of a model (terms in Sz, Sp, Sm; the same model hash), with the spin_model hash,
    version and commit in its meta. qmc-gsse reads it and copies the hash into every run folder."""
    m = load(src, cluster)
    if m.infinite:
        raise ValueError("an infinite model (bc infinite) is for DMRG; QMC needs a finite cluster")
    terms, const = m.canonical()
    S = m.uniform_S
    doc = {"format": FORMAT, "name": m.name, "energy_unit": m.energy_unit, "N": int(m.N),
           "S": S if S is not None else [t / 2 for t in m.twoS],
           "terms": [{"c": [complex(c).real, complex(c).imag], "ops": [[o, int(s)] for o, s in ops]} for c, ops in terms],
           "constant": [complex(const).real, complex(const).imag],
           "meta": {"spin_model_hash": m.hash, **provenance(), "written_by": "qmc_suite.spinmodel.explicit_document"}}
    return doc


def write_explicit(src, path, cluster=None) -> str:
    """Write explicit_document() to ``path``; returns the spin_model hash."""
    doc = explicit_document(src, cluster)
    Path(path).write_text(json.dumps(doc, indent=1))
    return doc["meta"]["spin_model_hash"]


# ---- sign certificate and support -----------------------------------------------------------------------------------
def engine_check(src, cluster=None, eps=-1.0) -> dict:
    """What qmc-gsse makes of the model: {claims, reason, gauge, gauge_text, u1, n_bonds, n_types, engine_hash}."""
    return _engine_tables(src, cluster, eps)[0]


def _engine_tables(src, cluster=None, eps=-1.0):
    """(engine_check's dict, the solved GsseTables or None when qmc-gsse refuses)."""
    from . import _core
    doc = explicit_document(src, cluster)
    try:
        t = _core.GsseTables(_core.read_spin_model(json.dumps(doc)), eps)
    except _core.GsseRefusal as e:
        return {"claims": False, "reason": str(e)}, None
    return ({"claims": True, "reason": "", "gauge": list(t.gauge), "gauge_text": t.gauge_text, "u1": bool(t.u1),
             "n_bonds": len(t.bonds), "n_types": int(t.n_types), "engine_hash": t.hash()}, t)


def certificate(src, cluster=None) -> dict:
    """The QMC sign certificate of a spin_model file.

    ``spin_model``: spin_model's F7 certificate of the whole H (pi rotations about local z, solved over GF(2)): sign-free
    under gauge G, or the transitions that carry the sign. ``qmc_gsse``: the same question per bond, as the SSE needs it
    (each bond's matrix, with the one-site terms shared out, must be <= 0 off the diagonal after one common gauge), and
    the multi-site refusal. ``sign_free``: both say sign-free."""
    m = load(src, cluster)
    c = sm().sign_certificate(m)
    e = engine_check(m)
    return {"name": m.name, "spin_model_hash": m.hash, "sign_free": bool(c["sign_free"]) and e["claims"],
            "spin_model": c, "qmc_gsse": e, **provenance()}


def support(src, cluster=None) -> dict:
    """Which qmc_suite engine claims the model, and why each other one refuses it (never silence)."""
    return _support(load(src, cluster))[0]


def _support(m):
    """(support()'s dict, qmc-gsse's solved tables or None, the qmc_suite Model or None) of a spin_model.Model."""
    out = {"name": m.name, "spin_model_hash": m.hash, "N": m.N, "S": sorted(set(m.S))}
    e, tables = _engine_tables(m)
    qm = None
    has_gfmc = importlib.util.find_spec(f"{__package__}.gfmc") is not None   # not in every distribution of qmc_suite
    out["qmc-gsse"] = {"claims": e["claims"], "reason": e["reason"] or "terms on one or two sites, sign-free under " +
                       e.get("gauge_text", "")}
    try:
        qm = to_qmc_model(m)
        kinds = sorted({k for k, _, _ in qm.terms})
        if set(kinds) <= {"zz", "hz", "hop"}:
            from . import _core
            ok = qm.is_sign_free() or _core.find_gauge(qm)
            out["qmc-sse"] = {"claims": bool(ok), "reason": "U(1) spin-1/2 XXZ terms" if ok else
                              "the hop signs are frustrated: no sublattice gauge makes them sign-free"}
        else:
            out["qmc-sse"] = {"claims": False, "reason": f"qmc-sse takes zz, hz, hop terms only; this model has {kinds}"}
        if has_gfmc:
            out["gfmc"] = {"claims": True, "reason": "spin-1/2 terms zz, hz, hop, hx, loop "
                           "(qmc_suite.gfmc.models.from_model): exact when sign-free, a fixed-node upper bound with a "
                           "node guide otherwise"}
    except ValueError as err:
        out["qmc-sse"] = {"claims": False, "reason": str(err)}
        if has_gfmc:
            out["gfmc"] = {"claims": False, "reason": str(err)}
    return out, tables, qm


# ---- support/1: the same answer per task, in the format shared by spin-model codes ------------------------------------
SUPPORT_SCHEMA = "support/1"
TASKS = ("ground_state", "spectrum", "thermodynamics", "dynamics", "quench", "classical_order")
# task -> engines that compute it, in order of preference (ground_state: see support_answer)
TASK_ENGINES = {"ground_state": ("gfmc", "qmc-gsse", "qmc-sse"), "spectrum": ("qmc-gsse",),
                "thermodynamics": ("qmc-gsse", "qmc-sse")}
NO_ENGINE = {
    "dynamics": "qmc_suite has no real-frequency dynamics: its engines sample in imaginary time and it does no "
                "analytic continuation",
    "quench": "qmc_suite has no real-time evolution",
    "classical_order": "qmc_suite samples quantum spins; it has no classical (vector-spin) Monte Carlo",
}
APPROX_LOW_T = ("ground state as the low-temperature limit of finite-temperature sampling (the temperature must lie "
                "below the finite-size gap)")
APPROX_FIXED_NODE = ("fixed-node upper bound on the ground-state energy (spin_model's sign certificate finds no pi "
                     "rotation that removes the sign problem; GFMC needs a node guide)")
APPROX_SECTORS = ("lowest energy of each total-S^z sector only, as the low-temperature limit of qmc-gsse's sector "
                  "energies (option sectors=); no momentum or point-group sectors and no higher levels in a sector")
GFMC_DIAGONAL = "model has no off-diagonal terms: nothing for GFMC to project"   # gfmc.models.Problem's refusal


def support_answer(src, cluster=None) -> dict:
    """The support/1 answer for a model: for each of the six tasks (ground_state, spectrum, thermodynamics, dynamics,
    quench, classical_order) {can, engine, cost, reasons, [approximation], [engines]}, plus schema, code, version,
    commit (qmc_suite.commit()), model_hash (the spin_model hash), spin_model_version and answered_by = "native".

    ``engines`` of a task holds the verdict {can, reason} of each engine that computes it. Each is support()'s verdict,
    except two that belong to one task only: for ``spectrum``, qmc-gsse needs a conserved total S^z (its sector
    energies; the reason is GsseTables.set_sectors' refusal), and for ``ground_state``, gfmc needs an off-diagonal term.
    - ground_state: gfmc when spin_model's sign certificate finds the model sign-free (exact, once the certificate's
      gauge is set on the model), else qmc-gsse or qmc-sse (the low-temperature limit), else gfmc (fixed-node bound);
    - thermodynamics: qmc-gsse, else qmc-sse;
    - spectrum: qmc-gsse's sector energies (the lowest level of each total-S^z sector);
    - dynamics, quench, classical_order: no engine (NO_ENGINE gives the reason).
    A model that qmc_suite refuses as a whole (bc infinite, or any other ValueError of support()) is "cannot" for every
    task, with that reason. ``cost`` is null: qmc_suite has no cost model per model file. A file that spin_model cannot
    load raises its error (there is no model hash to answer for)."""
    from . import __version__, commit
    m = load(src, cluster)
    s = sm()
    doc = {"schema": SUPPORT_SCHEMA, "code": "qmc_suite", "version": __version__, "commit": commit(),
           "model_hash": m.hash, "spin_model_version": str(getattr(s, "__version__", "unknown")),
           "answered_by": "native", "tasks": {}}
    tasks = doc["tasks"]

    def cannot(reasons, engines=None):
        t = {"can": False, "engine": None, "cost": None, "reasons": list(reasons)}
        if engines:
            t["engines"] = engines
        return t

    try:
        nat, tables, qm = _support(m)
    except ValueError as err:                       # the model as a whole (e.g. bc infinite)
        for t in TASKS:
            tasks[t] = cannot([NO_ENGINE[t] if t in NO_ENGINE else f"qmc_suite: {err}"])
        return doc
    ev = {k: {"can": bool(v["claims"]), "reason": str(v["reason"])} for k, v in nat.items()
          if isinstance(v, dict) and "claims" in v}
    gs_gfmc = ev.get("gfmc")
    if gs_gfmc and gs_gfmc["can"] and not any(k in ("hop", "hx", "loop") for k, _, _ in qm.terms):
        gs_gfmc = {"can": False, "reason": GFMC_DIAGONAL}
    sign_free = bool(gs_gfmc and gs_gfmc["can"] and s.sign_certificate(m)["sign_free"])
    for t in TASKS:
        if t in NO_ENGINE:
            tasks[t] = cannot([NO_ENGINE[t]])
            continue
        mine = {e: dict(ev[e]) for e in TASK_ENGINES[t] if e in ev}
        if t == "ground_state" and "gfmc" in mine:
            mine["gfmc"] = dict(gs_gfmc)
        if t == "spectrum" and mine.get("qmc-gsse", {}).get("can"):
            try:
                tables.set_sectors([0.0])               # the run-time check of sectors= (U(1) models only)
            except ValueError as err:
                mine["qmc-gsse"] = {"can": False, "reason": str(err)}
        order = list(TASK_ENGINES[t])
        if t == "ground_state" and not sign_free:       # GFMC is exact only when sign-free: the SSEs first then
            order = [e for e in order if e != "gfmc"] + ["gfmc"]
        claiming = [e for e in order if e in mine and mine[e]["can"]]
        if not claiming:
            tasks[t] = cannot([f"{e}: {v['reason']}" for e, v in mine.items()], mine)
            continue
        e = claiming[0]
        task = {"can": True, "engine": e, "cost": None, "reasons": []}
        if t == "ground_state" and (e != "gfmc" or not sign_free):
            task["approximation"] = APPROX_LOW_T if e != "gfmc" else APPROX_FIXED_NODE
        elif t == "spectrum":
            task["approximation"] = APPROX_SECTORS
        task["engines"] = mine
        tasks[t] = task
    return doc


# ---- qmc_suite Model <-> spin_model document ---------------------------------------------------------------------------
def to_document(model, name: str = "", energy_unit: str = "", positions=None) -> dict:
    """A qmc_suite Model (zz, hz, hop, hx, loop terms, constant) as a spin_model/1 explicit document (spin 1/2):
    zz J S^z_i S^z_j; hz h S^z_i; hop -t (S+_i S-_j + h.c.); hx -lam (S+_i + S-_i); loop -K (O_l + O_l^dag) with
    O_l = S+_{l0} S-_{l1} S+_{l2} ... along the loop. The gauge is not part of the Hamiltonian and is not written."""
    terms = []
    for kind, objs, amps in model.terms:
        for s, a in zip(objs, amps):
            s = [int(x) for x in s]
            a = float(a)
            if kind == "zz":
                terms.append({"c": a, "ops": [["Sz", s[0]], ["Sz", s[1]]]})
            elif kind == "hz":
                terms.append({"c": a, "ops": [["Sz", s[0]]]})
            elif kind == "hop":
                terms.append({"c": -a, "ops": [["Sp", s[0]], ["Sm", s[1]]], "hc": True})
            elif kind == "hx":
                terms.append({"c": -a, "ops": [["Sp", s[0]]], "hc": True})
            elif kind == "loop":
                terms.append({"c": -a, "ops": [["Sp" if k % 2 == 0 else "Sm", x] for k, x in enumerate(s)], "hc": True})
            else:
                raise ValueError(f"unknown term kind {kind!r}")
    doc = {"format": FORMAT, "name": name, "energy_unit": energy_unit, "N": int(model.n), "S": 0.5, "terms": terms,
           "constant": float(model.constant)}
    if positions is not None:
        doc["geometry"] = {"positions": [list(map(float, p)) for p in positions]}
    return doc


def to_qmc_model(src, cluster=None):
    """A spin-1/2 spin_model file as a qmc_suite Model, for qmc-sse, GFMC and the suite's ED. Raises ValueError with
    the reason when a term has no qmc_suite kind (S > 1/2, complex couplings, S^x S^x, S^z S^+, ...)."""
    from . import Model
    m = load(src, cluster)
    if any(t != 1 for t in m.twoS):
        raise ValueError(f"qmc_suite's Model is spin-1/2 only; this model has S = {sorted(set(m.S))}")
    terms, const = m.canonical()
    if abs(const.imag) > 1e-12:
        raise ValueError("complex constant")
    acc = {}
    for c, ops in terms:
        acc[tuple(ops)] = complex(c)
    used = set()
    zz, hz, hop, hx, loops = [], [], [], [], []
    bad = []
    for ops, c in acc.items():
        if ops in used:
            continue
        o = [x for x, _ in ops]
        s = [x for _, x in ops]
        text = f"{c.real:g} " + " ".join(f"{x}_{y}" for x, y in ops)
        if abs(c.imag) > 1e-12:
            bad.append(f"{c} {' '.join(f'{x}_{y}' for x, y in ops)}: complex coefficient")
            continue
        if o == ["Sz", "Sz"] and s[0] != s[1]:
            zz.append((s, c.real)); used.add(ops)
            continue
        if o == ["Sz"]:
            hz.append((s, c.real)); used.add(ops)
            continue
        flips = set(o) <= {"Sp", "Sm"} and len(set(s)) == len(s)
        kind = None
        if flips and len(o) == 1:
            kind = "hx"
        elif flips and len(o) >= 2 and o.count("Sp") == o.count("Sm"):
            kind = "hop" if len(o) == 2 else "loop"
        if kind is None:
            bad.append(f"{text}: no qmc_suite term kind (zz, hz, hop, hx, loop)")
            used.add(ops)
            continue
        partner = tuple((("Sm" if x == "Sp" else "Sp"), y) for x, y in ops)
        cp = acc.get(partner)
        used.add(ops); used.add(partner)
        if cp is None or abs(cp - c) > 1e-12 * max(1.0, abs(c)):
            bad.append(f"{text}: its Hermitian partner differs (qmc_suite's hop, hx and loop terms are real and symmetric)")
            continue
        if kind == "hx":
            hx.append((s, -c.real))
        elif kind == "hop":
            hop.append((s, -c.real))
        else:
            plus = [y for x, y in ops if x == "Sp"]
            minus = [y for x, y in ops if x == "Sm"]
            loops.append(([v for pair in zip(plus, minus) for v in pair], -c.real))
    if bad:
        raise ValueError("this model does not map onto qmc_suite's term kinds:\n  " + "\n  ".join(bad[:8]) +
                         ("\n  ..." if len(bad) > 8 else ""))
    q = Model(m.N)
    for kind, lst in (("zz", zz), ("hz", hz), ("hop", hop), ("hx", hx)):
        if lst:
            q.add(kind, [x for x, _ in lst], [a for _, a in lst])
    for sites, a in loops:
        q.add("loop", [sites], [a])
    q.constant = float(const.real)
    return q


def certificate_qmc(model, hilbert: str = "full") -> dict:
    """Sign certificate of a qmc_suite Model with qmc_suite's own gauges.

    hilbert="full": spin_model's certificate of the exported model (pi rotations about z, which include the sublattice
    gauge and the pi-flux rule), and the model's stored gauge checked with ``Model.sign_problems()``.
    hilbert="ice": on the ice manifold (2-in-2-out, the space of the ring and bulk models) only loop terms act off the
    diagonal; the certificate of the loop terms alone. K < 0 on hexagons gives the pi-flux rule
    (sum over every hexagon of the rotated sites = 1 mod 2), the gauge U of qmc_suite.gfmc.geometry.sign_rule_f."""
    if hilbert not in ("full", "ice"):
        raise ValueError("hilbert: full | ice")
    doc = to_document(model)
    if hilbert == "ice":
        kinds = {k for k, _, _ in model.terms}
        extra = sorted(kinds - {"zz", "hz", "loop"})
        if extra:
            return {"sign_free": False, "hilbert": "ice", "reason": f"terms {extra} leave the ice manifold"}
        doc["terms"] = [t for t in doc["terms"] if len(t["ops"]) >= 4]
    c = sm().sign_certificate(sm().load(doc))
    stored = list(model.sign_problems())
    rot = c.get("gauge", [])
    kind = None
    if c["sign_free"]:
        kind = "identity" if not rot else ("pi-flux rule (ice manifold)" if hilbert == "ice" else "pi rotation about z")
    return {"sign_free": bool(c["sign_free"]), "hilbert": hilbert, "gauge_kind": kind, "certificate": c,
            "stored_gauge_problems": stored}


# ---- the six built-in lattices as spin_model documents ------------------------------------------------------------
UNIT_CELLS = {
    "chain": ([[1.0]], [[0.0]]),
    "square": ([[1.0, 0.0], [0.0, 1.0]], [[0.0, 0.0]]),
    "triangular": ([[1.0, 0.0], [0.5, S3 / 2]], [[0.0, 0.0]]),
    "honeycomb": ([[1.0, 0.0], [0.5, S3 / 2]], [[0.0, 0.0], [0.5, S3 / 6]]),
    "kagome": ([[1.0, 0.0], [0.5, S3 / 2]], [[0.0, 0.0], [0.5, 0.0], [0.25, S3 / 4]]),
    "pyrochlore": ([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]],
                   [[0.0, 0.0, 0.0], [0.0, 0.25, 0.25], [0.25, 0.0, 0.25], [0.25, 0.25, 0.0]]),
}
CUBIC = [[-1, 1, 1], [1, -1, 1], [1, 1, -1]]


def cluster_matrix(spec: str):
    """(lattice, dim, d x d integer supercell matrix) of a qmc_suite cluster spec ("square:L=4", "pyrochlore:N=32",
    "<lattice>:M=a,b,c;d,e,f;g,h,i"), as Cluster.named builds it."""
    lat, arg = spec.split(":", 1)
    if lat not in UNIT_CELLS:
        raise ValueError(f"unknown lattice {lat!r}")
    dim = len(UNIT_CELLS[lat][0])
    if arg.startswith("L="):
        L = int(arg[2:])
        M = [[L * x for x in r] for r in CUBIC] if lat == "pyrochlore" else [[L if i == j else 0 for j in range(dim)] for i in range(dim)]
    elif arg.startswith("N=") and lat == "pyrochlore":
        N = int(arg[2:])
        if N == 32:
            M = [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
        elif N == 64:
            M = [[3, -1, -1], [-1, 3, -1], [-1, -1, 3]]
        else:
            L = round((N / 16) ** (1 / 3))
            if 16 * L ** 3 != N:
                raise ValueError("pyrochlore N must be 32, 64 or 16 L^3")
            M = [[L * x for x in r] for r in CUBIC]
    elif arg.startswith("M="):
        rows = [[int(x) for x in r.split(",")] for r in arg[2:].split(";")]
        full = [[1 if i == j else 0 for j in range(3)] for i in range(3)]
        for i, r in enumerate(rows[:3]):
            for j, x in enumerate(r[:3]):
                full[i][j] = x
        M = [r[:dim] for r in full[:dim]]
    else:
        raise ValueError(f"bad cluster spec {spec!r}")
    return lat, dim, M


def lattice_document(spec: str, terms=None, bonds=None, name: str = "", energy_unit: str = "J",
                     allow_alias: bool = False) -> dict:
    """A built-in lattice and cluster (qmc_suite spec, e.g. "kagome:L=3") as a spin_model/1 lattice-form document with
    the same unit cell, the same site order (cells in lexicographic order inside the supercell, basis index innermost;
    tests/python/test_spinmodel.py checks it against Cluster.named) and periodic boundaries. ``bonds`` defaults to
    {"J1": {"shell": 1}}; ``terms`` defaults to the Heisenberg model on J1 (exchange 1)."""
    lat, dim, M = cluster_matrix(spec)
    vec, basis = UNIT_CELLS[lat]
    diag = all(M[i][j] == 0 for i in range(dim) for j in range(dim) if i != j)
    cl = {"L": [M[i][i] for i in range(dim)], "bc": "periodic"} if diag and lat != "pyrochlore" else {"supercell": M}
    if allow_alias:
        cl["allow_alias"] = True
    return {"format": FORMAT, "name": name or f"{lat} ({spec})", "energy_unit": energy_unit,
            "lattice": {"vectors": vec, "basis": [{"pos": p, "S": 0.5} for p in basis]},
            "cluster": cl, "bonds": bonds if bonds is not None else {"J1": {"shell": 1}},
            "terms": terms if terms is not None else [{"on": "J1", "exchange": 1.0}], "constant": 0.0}


def site_permutation(cluster, model) -> list:
    """p with p[k] = the qmc_suite site of spin_model site k, matched by position modulo the cluster's superlattice
    (the identity for lattice_document of the same spec). Raises if the positions do not match one to one."""
    pos = model.geometry.get("positions")
    if pos is None:
        raise ValueError("the model carries no positions (geometry.positions): expand a lattice-form document")
    if len(pos) != cluster.n:
        raise ValueError(f"{len(pos)} sites against {cluster.n}")
    P = np.array([list(p) + [0.0] * (3 - len(p)) for p in pos])
    Q = np.array(cluster.pos)
    out = []
    for k in range(len(P)):
        d = [np.linalg.norm(np.asarray(cluster.min_image(list(P[k] - Q[i])))) for i in range(len(Q))]
        i = int(np.argmin(d))
        if d[i] > 1e-8:
            raise ValueError(f"spin_model site {k} at {P[k].tolist()} has no qmc_suite site")
        out.append(i)
    if sorted(out) != list(range(len(Q))):
        raise ValueError("the position match is not a permutation")
    return out



# ---- exact finite-temperature reference (what qmc-gsse measures) ---------------------------------------------------------
def thermal_reference(src, T, pattern=None, cluster=None, max_dim=20000) -> dict:
    """Exact thermal averages per site from full diagonalization (by total-S^z sector when H conserves it), with the
    spin_model reference Hamiltonian (spin_model.ed.hamiltonian):
      E = <H>/N, C = beta^2 (<H^2> - <H>^2)/N,
      M2 = <M^2>/N, chiz = (1/N) [sum_nm |<n|M|m>|^2 (e^{-beta E_n} - e^{-beta E_m}) / (Z (E_m - E_n)) - beta <M>^2]
           (Kubo; beta e^{-beta E_n} / Z when E_n = E_m), M = sum_i S^z_i in each site's frame;
      with a pattern w_i: Ms = sum w_i S^z_i, Ms2 = <Ms^2>/N, chis its Kubo susceptibility the same way.
    Returns {name: array over T}. Dense, so each block must have at most max_dim states."""
    s = sm()
    m = load(src, cluster)
    Ts = np.atleast_1d(np.asarray(T, float))
    w = None if pattern is None else np.asarray(pattern, float)
    conserved = s.checks.conserves_sz(m)
    blocks = []
    if conserved:
        for tsz in s.ed.sectors(m):
            n = s.ed.sector_dim(m, tsz)
            if n == 0:
                continue
            if n > max_dim:
                raise ValueError(f"sector 2Sz={tsz} has {n} states > max_dim")
            H, st = s.ed.hamiltonian(m, tsz)
            blocks.append((H, st))
    else:
        if m.hilbert_dim() > max_dim:
            raise ValueError(f"{m.hilbert_dim()} states > max_dim")
        H, st = s.ed.hamiltonian(m, None)
        blocks.append((H, st))
    eig = []
    for H, st in blocks:
        Hd = H.toarray() if hasattr(H, "toarray") else np.asarray(H)
        if np.abs(Hd.imag).max(initial=0) < 1e-13:
            Hd = Hd.real
        if conserved and w is None:                # eigenvalues are enough: M is a number in each sector
            E = np.linalg.eigvalsh(Hd)
            eig.append((E, float(s.ed.sz_values(m, st[:1]).sum()), None))
            continue
        E, V = np.linalg.eigh(Hd)
        z = s.ed.sz_values(m, st)                  # (N, states)
        Mdiag = z.sum(0)
        # in a sector of conserved total S^z, M is the number m: carried as a scalar (no transform)
        Mn = float(Mdiag[0]) if conserved else (V.conj().T * Mdiag) @ V
        Msn = None if w is None else (V.conj().T * (w @ z)) @ V
        eig.append((E, Mn, Msn))
    E0 = min(e[0].min() for e in eig)
    N = m.N
    out = {k: [] for k in ("E", "C", "M", "M2", "chiz") + (() if w is None else ("Ms", "Ms2", "chis"))}
    for t in Ts:
        b = 1.0 / t
        Z = sum(np.exp(-b * (e[0] - E0)).sum() for e in eig)
        acc = dict(E=0.0, E2=0.0, M=0.0, M2=0.0, KM=0.0, Ms=0.0, Ms2=0.0, KMs=0.0)
        for E, Mn, Msn in eig:
            p = np.exp(-b * (E - E0)) / Z
            acc["E"] += p @ E
            acc["E2"] += p @ E ** 2
            F = None
            for A, k1, k2, k3 in ((Mn, "M", "M2", "KM"), (Msn, "Ms", "Ms2", "KMs")):
                if A is None:
                    continue
                if np.isscalar(A):                               # A = a times the identity on this block
                    acc[k1] += A * p.sum()
                    acc[k2] += A * A * p.sum()
                    acc[k3] += A * A * b * p.sum()
                    continue
                if F is None:
                    dE = E[None, :] - E[:, None]                 # E_m - E_n
                    with np.errstate(divide="ignore", invalid="ignore"):
                        F = np.where(np.abs(dE) > 1e-10 * max(1.0, abs(E0)), (p[:, None] - p[None, :]) / dE,
                                     b * p[:, None])
                acc[k1] += p @ np.real(np.diag(A))
                acc[k2] += p @ np.real(np.einsum("nm,mn->n", A, A))
                acc[k3] += float(np.sum(np.abs(A) ** 2 * F))
        out["E"].append(acc["E"] / N)
        out["C"].append(b * b * (acc["E2"] - acc["E"] ** 2) / N)
        out["M"].append(acc["M"] / N)
        out["M2"].append(acc["M2"] / N)
        out["chiz"].append((acc["KM"] - b * acc["M"] ** 2) / N)
        if w is not None:
            out["Ms"].append(acc["Ms"] / N)
            out["Ms2"].append(acc["Ms2"] / N)
            out["chis"].append((acc["KMs"] - b * acc["Ms"] ** 2) / N)
    res = {k: np.array(v) for k, v in out.items()}
    res["T"] = Ts
    res["conserves_sz"] = conserved
    return res

# ---- running qmc-gsse ----------------------------------------------------------------------------------------------
def run_gsse(src, out, T, cluster=None, sweeps=100000, therm=10000, bin=100, seed=1, stream=0, threads=1,
             model_path=None, **opts):
    """Write the explicit form next to the run folder (``<out>.model.json`` unless model_path is given) and run
    qmc-gsse on it (qmc_suite.api.run_program); returns its Result. A refused model raises RuntimeError with every
    reason."""
    from .api import run_program
    path = Path(model_path) if model_path else Path(str(out).rstrip("/") + ".model.json")
    write_explicit(src, path, cluster)
    return run_program("qmc-gsse", out, model=str(path), T=T, sweeps=sweeps, therm=therm, bin=bin, seed=seed,
                       stream=stream, threads=threads, **opts)


# ---- command line --------------------------------------------------------------------------------------------------
def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m qmc_suite.spinmodel",
                                 description="qmc_suite and spin_model/1 files (stage S7)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c, h in (("explicit", "write the explicit form qmc-gsse reads (stdout)"),
                 ("certificate", "QMC sign certificate (JSON)"), ("support", "which engine claims the model (JSON)"),
                 ("support1", "the support/1 answer: which tasks qmc_suite can run on the model (JSON)")):
        p = sub.add_parser(c, help=h)
        p.add_argument("file", help="spin_model/1 file (lattice or explicit form), or an example name with --example")
        p.add_argument("--cluster", default=None, help="JSON cluster replacing a lattice-form cluster")
        p.add_argument("--example", action="store_true", help="file is a spin_model example name")
    p = sub.add_parser("lattice", help="a built-in lattice as a spin_model lattice-form document (stdout)")
    p.add_argument("spec", help='qmc_suite cluster spec, e.g. "pyrochlore:L=1"')
    a = ap.parse_args(argv)
    if a.cmd == "lattice":
        print(json.dumps(lattice_document(a.spec), indent=1))
        return 0
    src = sm().examples.load(a.file) if a.example else a.file
    cl = json.loads(a.cluster) if a.cluster else None
    if a.cmd == "explicit":
        print(json.dumps(explicit_document(src, cl), indent=1))
    elif a.cmd == "certificate":
        print(json.dumps(certificate(src, cl), indent=1, default=str))
    elif a.cmd == "support1":
        print(json.dumps(support_answer(src, cl), indent=1))
    else:
        print(json.dumps(support(src, cl), indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
