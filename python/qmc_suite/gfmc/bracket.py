"""`qmc gfmc bracket`: the rigorous two-sided bound on the ground energy of a model with a sign problem from its
sign-free partner.

If H_- and H_+ have the same diagonal and H_+'s off-diagonal elements are -|those of H_-| (e.g. the pyrochlore XXZ at
-|J±| and +|J±|), then for every state <psi|H_-|psi> >= <|psi||H_+||psi|>, so E0(H_-) >= E0(H_+): the exact GFMC of
H_+ is a lower bound. The fixed-node GFMC of H_- with any signed guide is an upper bound. With a second fixed-node run
at gamma > 0, E(0) - (E(gamma) - E(0))/gamma (the secant of the concave E(gamma), E(-1) = E0) is a tighter upper bound.
"""
import json
import os

import numpy as np

from .run import run


def _energy(folder, L=None):
    r = json.load(open(os.path.join(folder, "result.json")))
    rows = {int(x["L"]): x for x in r["E"]}
    L = max(rows) if L is None else int(L)
    return rows[L]["E"], rows[L]["err"], r


def bracket_from_runs(plus, minus, minus_gamma=None, gamma=None, L=None):
    """Bracket from finished run folders (plus: exact run of H_+, minus: fixed node of H_- at gamma 0, minus_gamma:
    the same guide at gamma > 0). Errors are the runs' block-jackknife errors, propagated as independent."""
    ep, sp, rp = _energy(plus, L)
    em, sm, rm = _energy(minus, L)
    out = {"lower": ep, "lower_err": sp, "upper": em, "upper_err": sm, "L": L,
           "lower_kind": rp["estimate_kind"], "upper_kind": rm["estimate_kind"],
           "flags": {"plus": rp["flags"], "minus": rm["flags"]}}
    if "fixed-node" in rp["flags"]:
        out["warning"] = "the + run met sign-violating moves: it is not an exact lower bound"
    if minus_gamma is not None:
        eg, sg, rg = _energy(minus_gamma, L)
        g = float(gamma)
        out["secant"] = em - (eg - em) / g
        out["secant_err"] = float(np.hypot((1 + 1 / g) * sm, sg / g))
        out["gamma"] = g
        out["E_gamma"], out["E_gamma_err"] = eg, sg
        out["flags"]["minus_gamma"] = rg["flags"]
        out["upper_best"] = min(em, out["secant"])
    else:
        out["upper_best"] = em
    out["width"] = out["upper_best"] - ep
    return out


def check_partner(plus_problem, minus_problem):
    """H_+ must have the same moves and diagonal as H_-, with amplitudes |amp_-| (gauged basis)."""
    a, b = plus_problem, minus_problem
    if a.K != b.K or not np.array_equal(a.msites, b.msites) or not np.allclose(a.amp, np.abs(b.amp)):
        raise ValueError("bracket: the + model is not the sign-free partner of the - model (moves or |amplitudes| "
                         "differ)")
    if a.hash == b.hash:
        raise ValueError("bracket: the two models are identical")
    if not (np.array_equal(a.zz[0], b.zz[0]) and np.allclose(a.zz[2], b.zz[2]) and np.allclose(a.hz[1], b.hz[1])
            and a.constant == b.constant):
        raise ValueError("bracket: the diagonals differ")


def bracket(plus_problem, minus_problem, guide_plus, guide_minus, out, gamma=None, L=None, **run_kw):
    """Run (or reuse finished) out/plus, out/minus and, with gamma, out/minus_gamma; write out/bracket.json."""
    check_partner(plus_problem, minus_problem)
    os.makedirs(out, exist_ok=True)
    seed = int(run_kw.pop("seed", 0))
    jobs = [("plus", plus_problem, guide_plus, 0.0, seed), ("minus", minus_problem, guide_minus, 0.0, seed + 1)]
    if gamma:
        jobs.append(("minus_gamma", minus_problem, guide_minus, float(gamma), seed + 2))
    for name, p, g, gm, sd in jobs:
        d = os.path.join(out, name)
        if not os.path.exists(os.path.join(d, "summary.csv")):
            run(p, g, d, gamma=gm, seed=sd, **run_kw)
    res = bracket_from_runs(os.path.join(out, "plus"), os.path.join(out, "minus"),
                            os.path.join(out, "minus_gamma") if gamma else None, gamma, L)
    json.dump(res, open(os.path.join(out, "bracket.json"), "w"), indent=1)
    return res
