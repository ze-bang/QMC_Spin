"""The support/1 answer (qmc_suite.spinmodel.support_answer, command ``support1``): for each of six tasks, can or
cannot, the engine, the reasons and what an approximate answer gives up, in the format spin-model codes share.
Checked here: the format's rules on every spin_model example and on crafted models (a three-site term, a frustrated
triangle, a spin-2 chain, an infinite chain, a model without off-diagonal terms); every engine verdict equals
support()'s (two task-specific verdicts aside); the task table; the command line; qmc_suite.commit()."""
import importlib.util
import json
import re

import pytest

import qmc_suite as q
from qmc_suite import spinmodel as smf

sm = smf.sm()
HAS_GFMC = importlib.util.find_spec("qmc_suite.gfmc") is not None
TASKS = ("ground_state", "spectrum", "thermodynamics", "dynamics", "quench", "classical_order")


def chain(n, terms, S=0.5):
    return {"format": "spin_model/1", "name": "chain", "N": n, "S": S, "terms": terms}


def bonds(n, **kw):
    return [{"sites": [i, i + 1], **kw} for i in range(n - 1)]


CRAFTED = {
    # Heisenberg chain + one S^z S^z S^z term: qmc-gsse takes one- and two-site terms only
    "three_site_zzz": chain(4, bonds(4, exchange=1.0) + [{"c": 0.3, "ops": [["Sz", 0], ["Sz", 1], ["Sz", 2]]}]),
    # antiferromagnetic XY exchange around a triangle: frustrated hop signs
    "frustrated_xy_triangle": chain(3, [{"exchange": [1.0, 1.0, 0.0], "sites": [i, j]} for i, j in ((0, 1), (1, 2), (0, 2))]),
    # open spin-2 Heisenberg chain: qmc-gsse only (qmc-sse and GFMC are spin-1/2)
    "spin2_chain": chain(6, bonds(6, exchange=1.0), S=2),
    # Ising chain in a longitudinal field: no off-diagonal term
    "ising_field": chain(4, bonds(4, exchange=[0.0, 0.0, -1.0]) + [{"sites": [i], "field": [0.0, 0.0, -0.2]}
                                                                    for i in range(4)]),
}


def models():
    out = {n: sm.examples.load(n) for n in sorted(sm.examples.names())}
    out.update({n: sm.load(d) for n, d in CRAFTED.items()})
    out["infinite_chain"] = sm.load(sm.examples.document("xxz_chain"), cluster={"L": [2], "bc": "infinite"})
    return out


MODELS = models()


def format_problems(a):
    """The rules of support/1 (the format's JSON schema, written out)."""
    p = []
    for k in ("schema", "code", "version", "commit", "model_hash", "spin_model_version", "tasks"):
        if k not in a:
            p.append(f"missing {k}")
    if a.get("schema") != "support/1":
        p.append("schema")
    for k in ("code", "version", "commit", "spin_model_version", "answered_by"):
        if k in a and not (isinstance(a[k], str) and a[k]):
            p.append(f"{k}: a non-empty string")
    if not re.fullmatch(r"[0-9a-f]{64}", str(a.get("model_hash"))):
        p.append("model_hash")
    tasks = a.get("tasks", {})
    if set(tasks) != set(TASKS):
        p.append(f"tasks {sorted(tasks)}")
    for n, t in tasks.items():
        for k in ("can", "engine", "cost", "reasons"):
            if k not in t:
                p.append(f"{n}: missing {k}")
        if not isinstance(t.get("can"), bool):
            p.append(f"{n}: can")
        r = t.get("reasons")
        if not (isinstance(r, list) and all(isinstance(x, str) and x for x in r)):
            p.append(f"{n}: reasons")
        elif t.get("can") and (r or not (isinstance(t.get("engine"), str) and t["engine"])):
            p.append(f"{n}: a 'can' has no reasons and names its engine")
        elif not t.get("can") and not r:
            p.append(f"{n}: a 'cannot' has at least one reason")
        c = t.get("cost")
        if c is not None and not (isinstance(c, dict) and {"core_hours", "memory_gb"} <= set(c)):
            p.append(f"{n}: cost")
        if "approximation" in t and not (isinstance(t["approximation"], str) and t["approximation"]):
            p.append(f"{n}: approximation")
        for e, v in t.get("engines", {}).items():
            if set(v) != {"can", "reason"} or not isinstance(v["can"], bool) or not isinstance(v["reason"], str):
                p.append(f"{n}: engines[{e}]")
    return p


@pytest.mark.parametrize("name", sorted(MODELS))
def test_answer_is_well_formed(name):
    m = MODELS[name]
    a = smf.support_answer(m)
    assert format_problems(a) == [], format_problems(a)
    assert a["model_hash"] == m.hash and a["code"] == "qmc_suite" and a["answered_by"] == "native"
    assert a["version"] == q.__version__ and a["commit"] == q.commit()
    assert json.loads(json.dumps(a)) == a                     # plain JSON
    for t in ("dynamics", "quench", "classical_order"):
        assert a["tasks"][t] == {"can": False, "engine": None, "cost": None, "reasons": [smf.NO_ENGINE[t]]}


@pytest.mark.parametrize("name", sorted(n for n in MODELS if n != "infinite_chain"))
def test_engine_verdicts_are_support_s(name):
    """Every engine verdict of support() appears unchanged under the tasks that engine computes; the only differences
    are spectrum's qmc-gsse (needs conserved total S^z) and ground_state's gfmc (needs an off-diagonal term)."""
    m = MODELS[name]
    nat = {k: {"can": v["claims"], "reason": v["reason"]} for k, v in smf.support(m).items()
           if isinstance(v, dict) and "claims" in v}
    a = smf.support_answer(m)
    for t, engines in smf.TASK_ENGINES.items():
        ts = a["tasks"][t]
        assert set(ts["engines"]) == {e for e in engines if e in nat}, (t, ts)
        for e, v in ts["engines"].items():
            if (t, e) == ("spectrum", "qmc-gsse") and nat[e]["can"] and not v["can"]:
                assert v["reason"] == "sectors: the model does not conserve total S^z, so its sectors are not defined"
                assert not smf.engine_check(m)["u1"]
            elif (t, e) == ("ground_state", "gfmc") and nat[e]["can"] and not v["can"]:
                assert v["reason"] == smf.GFMC_DIAGONAL
            else:
                assert v == nat[e], (t, e, v, nat[e])
        # can = some engine claims the task; a 'cannot' lists every engine's reason in order
        assert ts["can"] == any(v["can"] for v in ts["engines"].values())
        if ts["can"]:
            assert ts["engines"][ts["engine"]]["can"]
        else:
            assert ts["reasons"] == [f"{e}: {v['reason']}" for e, v in ts["engines"].items()]


def test_task_table():
    A = {n: smf.support_answer(m)["tasks"] for n, m in MODELS.items()}
    # sign-free spin-1/2 U(1) chain: GFMC exact; thermodynamics by qmc-gsse; spectrum as sector energies
    gs = A["xxz_chain"]["ground_state"]
    if HAS_GFMC:
        assert gs["engine"] == "gfmc" and "approximation" not in gs
    else:
        assert gs["engine"] == "qmc-gsse" and gs["approximation"] == smf.APPROX_LOW_T
    assert A["xxz_chain"]["thermodynamics"]["engine"] == "qmc-gsse"
    assert "approximation" not in A["xxz_chain"]["thermodynamics"]
    sp = A["xxz_chain"]["spectrum"]
    assert sp["can"] and sp["engine"] == "qmc-gsse" and sp["approximation"] == smf.APPROX_SECTORS
    # transverse field: no conserved total S^z, so no sector energies; thermodynamics still by qmc-gsse
    sp = A["tfim_chain"]["spectrum"]
    assert not sp["can"] and sp["reasons"] == ["qmc-gsse: sectors: the model does not conserve total S^z, so its "
                                               "sectors are not defined"]
    assert A["tfim_chain"]["thermodynamics"]["engine"] == "qmc-gsse"
    # spin 2: qmc-gsse only, the ground state as the low-temperature limit
    assert A["spin2_chain"]["thermodynamics"]["engine"] == "qmc-gsse"
    assert A["spin2_chain"]["thermodynamics"]["engines"]["qmc-sse"]["can"] is False
    assert A["spin2_chain"]["ground_state"]["engine"] == "qmc-gsse"
    assert A["spin2_chain"]["ground_state"]["approximation"] == smf.APPROX_LOW_T
    # frustrated triangle: no SSE; GFMC as a fixed-node bound
    th = A["frustrated_xy_triangle"]["thermodynamics"]
    assert not th["can"] and th["reasons"][0].startswith("qmc-gsse: ") and "frustrated" in th["reasons"][0]
    gs = A["frustrated_xy_triangle"]["ground_state"]
    if HAS_GFMC:
        assert gs["engine"] == "gfmc" and gs["approximation"] == smf.APPROX_FIXED_NODE
    else:
        assert not gs["can"]
    # ring exchange: sign-free but on four sites; only GFMC takes it, exactly
    gs = A["square_ring_exchange"]["ground_state"]
    if HAS_GFMC:
        assert gs["engine"] == "gfmc" and "approximation" not in gs
    assert not A["square_ring_exchange"]["thermodynamics"]["can"]
    # a three-site term: nothing
    for t in TASKS:
        assert not A["three_site_zzz"][t]["can"]
    assert any("qmc-gsse: " in r and "three or more sites" in r for r in A["three_site_zzz"]["ground_state"]["reasons"])
    # no off-diagonal term: GFMC has nothing to project (support() still says it claims); qmc-gsse at low T
    gs = A["ising_field"]["ground_state"]
    assert gs["engine"] == "qmc-gsse" and gs["approximation"] == smf.APPROX_LOW_T
    if HAS_GFMC:
        assert smf.support(MODELS["ising_field"])["gfmc"]["claims"] is True
        assert gs["engines"]["gfmc"] == {"can": False, "reason": smf.GFMC_DIAGONAL}
    # an infinite model is refused as a whole, for every task, with qmc_suite's reason
    inf = A["infinite_chain"]
    for t in ("ground_state", "spectrum", "thermodynamics"):
        assert inf[t]["can"] is False and len(inf[t]["reasons"]) == 1 and "engines" not in inf[t]
        assert inf[t]["reasons"][0] == "qmc_suite: an infinite model (bc infinite) is for DMRG; QMC needs a finite cluster"
    with pytest.raises(ValueError, match="infinite"):
        smf.support(MODELS["infinite_chain"])                  # support() itself still raises


def test_command_line(tmp_path, capsys):
    p = tmp_path / "m.json"
    p.write_text(json.dumps(CRAFTED["frustrated_xy_triangle"]))
    assert smf.main(["support1", str(p)]) == 0
    assert json.loads(capsys.readouterr().out) == smf.support_answer(str(p))
    assert smf.main(["support1", "--example", "xxz_chain"]) == 0
    assert json.loads(capsys.readouterr().out) == smf.support_answer(sm.examples.load("xxz_chain"))


def test_commit_is_the_build_s():
    c = q.commit()
    assert isinstance(c, str) and c and c == q.build_info()["commit"]
    assert c.endswith("-dirty") == q.build_info()["dirty"]
