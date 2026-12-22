"""`qmc gfmc run|plan|bracket key=value ...` (docs/gfmc.md).

Models   model=pyrochlore_xxz cluster=pyrochlore:N=64 Jpm=0.05 [Jzz=1 h=0]
         model=ring cluster=... [K=1 classes=hex]            (ice manifold; sector=Px,Py,Pz, default 0,0,0)
         model=bulk cluster=... Khex= c7= nu_mean= a8= b8= Kchain= Ksite= V=     (couplings in Jzz units)
         model=chain L_chain=<sites> [Jz=1 Jxy=1 marshall=1]   (marshall=1 needs an even number of sites)
         The keys outside [...] have no default (model=, cluster= or L_chain=, Jpm=, the bulk couplings): a command
         without one is refused, naming it.
Guides   guide=<g>[*<g>...] (default guide=uniform) with <g> = uniform | hexjastrow:0.15 | loopjastrow:bh,b8,bc,bs |
         monopole[:a=0.5,b=0,sign=trivial|U|dress|Udress] | sign:U|dress|Udress   (monopole without a: the default
         min(0.5, 0.2 ln 1/|J±|), which needs Jpm=); node=<g> importance=<g> for separate node and importance guides
         (default importance=uniform);
         sign_order=primitive_scan takes the U sign rule's free variables in the order
         Cluster.site_order("primitive_scan") (default: the suite's site order; any other value is refused).
Run      walkers dtau n_eq n_meas L=0,20,50 seed gamma fw=0,20,40 fw_obs=cij,mono fw_every fw_L grad=0,25,50
         device=auto|cpu|gpu mem_budget=4G checkpoint_every stop_after allow_dirty init_sweeps kmax_margin kv_margin
bracket  guide_minus=<g> [guide_plus=monopole gamma=1] with model=pyrochlore_xxz Jpm=|J|: runs +|J| (exact) and -|J|
         (fixed node) into out/plus, out/minus (and out/minus_gamma) and writes out/bracket.json.
"""
import json
import sys

from .. import Cluster
from . import guides as G
from . import models as Mo
from .run import DEFAULTS, dry_run, run

MODEL_KEYS = {"model", "cluster", "Jpm", "Jzz", "h", "K", "classes", "x", "f", "L_chain", "Jz", "Jxy", "marshall",
              "sign_order", "guide", "node", "importance", "guide_plus", "guide_minus", "out"} | set(Mo.BULK_KEYS)
MODELS = ("pyrochlore_xxz", "ring", "bulk", "chain")
# The only defaults of the keys above, each written in the help as key=value: the energy unit, an absent field, the
# hexagon loops, the Marshall gauge and the uniform guide. A size, coupling or model has none (_given refuses it).
SHOWN_DEFAULTS = {"Jzz": "1", "h": "0", "K": "1", "classes": "hex", "Jz": "1", "Jxy": "1", "marshall": "1",
                  "guide": "uniform", "importance": "uniform", "guide_plus": "monopole"}


def _given(kv, key, what):
    """kv[key]; a key without a default that is left out is refused, saying what it is."""
    if key not in kv:
        raise SystemExit(f"{key}= is required ({what}); it has no default")
    return kv[key]


def _opt(kv, key):
    """kv[key], or the default the help states for it (SHOWN_DEFAULTS)."""
    return kv.get(key, SHOWN_DEFAULTS[key])


def _num(v):
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def _bytes(v):
    v = str(v)
    mult = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}
    return int(float(v[:-1]) * mult[v[-1].upper()]) if v[-1].upper() in mult else int(float(v))


def parse(argv):
    kv = {}
    for a in argv:
        if "=" not in a:
            raise SystemExit(f"arguments are key=value (got {a!r})")
        k, v = a.split("=", 1)
        kv[k] = v
    return kv


def make_problem(kv, jpm=None):
    m = _given(kv, "model", "one of " + ", ".join(MODELS))
    if m not in MODELS:
        raise SystemExit(f"unknown model {m!r} (one of {', '.join(MODELS)})")
    if m == "chain":
        L = int(_given(kv, "L_chain", "model=chain: the number of sites"))
        return Mo.chain_heisenberg(L, float(_opt(kv, "Jz")), float(_opt(kv, "Jxy")), bool(int(_opt(kv, "marshall"))))
    name = _given(kv, "cluster", f"model={m}: a Cluster.named string such as pyrochlore:N=64")
    if m == "pyrochlore_xxz":
        J = float(_given(kv, "Jpm", "model=pyrochlore_xxz: the coupling J±")) if jpm is None else jpm
        cl = Cluster.named(name)
        return cl, Mo.pyrochlore_xxz(cl, float(_opt(kv, "Jzz")), Jpm=J, h=float(_opt(kv, "h")))
    if m == "ring":
        cl = Cluster.named(name)
        return cl, Mo.ring_model(cl, float(_opt(kv, "K")), tuple(_opt(kv, "classes").split("+")))
    if "x" in kv or "f" in kv:
        from .. import gfmc
        if not hasattr(gfmc, "bulk_series_couplings"):
            raise SystemExit("model=bulk x= f=: the series couplings are not part of this release; give the "
                             "couplings in Jzz units instead: " + " ".join(f"{k}=" for k in Mo.BULK_KEYS))
        c = gfmc.bulk_series_couplings(*(float(_given(kv, k, "model=bulk x= f=")) for k in ("x", "f")))
    else:
        what = "model=bulk: its couplings in Jzz units " + " ".join(f"{k}=" for k in Mo.BULK_KEYS)
        c = {k: float(_given(kv, k, what)) for k in Mo.BULK_KEYS}
    cl = Cluster.named(name)
    return cl, Mo.bulk_model(cl, c)


def make_guide(spec, kv, jpm=None):
    order = kv.get("sign_order")
    parts = []
    for term in spec.split("*"):
        name, _, arg = term.partition(":")
        if name == "uniform":
            parts.append(G.Uniform())
        elif name == "hexjastrow":
            parts.append(G.HexJastrow(float(arg)))
        elif name == "loopjastrow":
            parts.append(G.LoopJastrow([float(v) for v in arg.split(",")]))
        elif name == "sign":
            parts.append(G.SignRule(arg, order=order))
        elif name == "monopole":
            o = dict(x.split("=") for x in arg.split(",") if x) if arg else {}
            if "a" in o:
                a = float(o["a"])
            else:
                what = "guide=monopole without a=: a = min(0.5, 0.2 ln 1/|J±|)"
                a = G.default_monopole_a(jpm if jpm is not None else float(_given(kv, "Jpm", what)))
            parts.append(G.MonopolePenalty(a, float(o.get("b", 0)), o.get("sign", "trivial"),
                                           allow_pair_binding=bool(int(o.get("allow_pair_binding", 0))), order=order))
        else:
            raise SystemExit(f"unknown guide {name!r}")
    return parts[0] if len(parts) == 1 else G.Combined(*parts)


def run_options(kv):
    out = {}
    for k, v in kv.items():
        if k in MODEL_KEYS:
            continue
        if k not in DEFAULTS:
            raise SystemExit(f"unknown option {k!r}")
        if k in ("L", "fw", "grad"):
            out[k] = tuple(int(x) for x in v.split(",") if x)
        elif k == "fw_obs":
            out[k] = tuple(x for x in v.split(",") if x) if not v.startswith("sq:") else (v,)
        elif k == "sector":
            out[k] = tuple(int(x) for x in v.split(","))
        elif k == "mem_budget":
            out[k] = _bytes(v)
        elif k in ("init", "device"):
            out[k] = v
        else:
            out[k] = _num(v)
    return out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("run", "plan", "bracket"):
        print(__doc__)
        return 2
    cmd, kv = argv[0], parse(argv[1:])
    opts = run_options(kv)
    if cmd == "bracket":
        from .bracket import bracket
        J = abs(float(_given(kv, "Jpm", "qmc gfmc bracket: |J±|")))
        clp, pp = make_problem(kv, +J)
        _, pm = make_problem(kv, -J)
        gp = make_guide(_opt(kv, "guide_plus"), kv, +J)
        gm = make_guide(_given(kv, "guide_minus", "qmc gfmc bracket: the guide of the -|J±| run"), kv, -J)
        gamma = opts.pop("gamma", None)
        res = bracket(pp, pm, gp, gm, _given(kv, "out", "qmc gfmc bracket: a new folder"), gamma=gamma or None, **opts)
        print(json.dumps(res, indent=1, default=str))
        return 0
    cl, p = make_problem(kv)
    if "node" in kv or "importance" in kv:
        g = G.Product(node=make_guide(_given(kv, "node", "importance= goes with node=, the node guide"), kv),
                      importance=make_guide(_opt(kv, "importance"), kv))
    else:
        g = make_guide(_opt(kv, "guide"), kv)
    if cmd == "plan":
        print(json.dumps(dry_run(p, g, **opts), indent=1, default=str))
        return 0
    res = run(p, g, _given(kv, "out", "qmc gfmc run: a new run folder"), **opts)
    return 0 if res is not None or opts.get("stop_after") else 1


if __name__ == "__main__":
    sys.exit(main())
