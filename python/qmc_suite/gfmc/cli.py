"""`qmc gfmc run|plan|bracket key=value ...` (docs/gfmc.md).

Models   model=pyrochlore_xxz cluster=pyrochlore:N=64 Jpm=0.05 [Jzz=1 h=0]
         model=ring cluster=... [K=1 classes=hex]            (ice manifold; sector=Px,Py,Pz, default 0,0,0)
         model=bulk cluster=... Khex= c7= nu_mean= a8= b8= Kchain= Ksite= V=     (couplings in Jzz units)
         model=chain L_chain=32 [Jz=1 Jxy=1 marshall=1]
Guides   guide=<g>[*<g>...] with <g> = uniform | hexjastrow:0.15 | loopjastrow:bh,b8,bc,bs |
         monopole[:a=0.5,b=0,sign=trivial|U|dress|Udress] | sign:U|dress|Udress   (monopole without a: the default
         min(0.5, 0.2 ln 1/|J±|)); node=<g> importance=<g> for separate node and importance guides;
         sign_order=primitive_scan takes the U sign rule's free variables in the order
         Cluster.site_order("primitive_scan") (default: the suite's site order; any other value is refused).
Run      walkers dtau n_eq n_meas L=0,20,50 seed gamma fw=0,20,40 fw_obs=cij,mono fw_every fw_L grad=0,25,50
         device=auto|cpu|gpu mem_budget=4G checkpoint_every stop_after allow_dirty init_sweeps kmax_margin kv_margin
bracket  guide_plus=<g> guide_minus=<g> [gamma=1] with model=pyrochlore_xxz Jpm=|J|: runs +|J| (exact) and -|J|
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
    m = kv.get("model", "pyrochlore_xxz")
    if m == "chain":
        L = int(kv.get("L_chain", kv.get("Lc", 32)))
        cl, p = Mo.chain_heisenberg(L, float(kv.get("Jz", 1)), float(kv.get("Jxy", 1)), bool(int(kv.get("marshall", 1))))
        return cl, p
    cl = Cluster.named(kv.get("cluster", "pyrochlore:N=64"))
    if m == "pyrochlore_xxz":
        J = float(kv["Jpm"]) if jpm is None else jpm
        return cl, Mo.pyrochlore_xxz(cl, float(kv.get("Jzz", 1)), J, float(kv.get("h", 0)))
    if m == "ring":
        return cl, Mo.ring_model(cl, float(kv.get("K", 1)), tuple(kv.get("classes", "hex").split("+")))
    if m == "bulk":
        if "x" in kv:
            from .. import gfmc
            if not hasattr(gfmc, "bulk_series_couplings"):
                raise SystemExit("model=bulk x= f=: the series couplings are not part of this release; give the "
                                 "couplings in Jzz units instead: " + " ".join(f"{k}=" for k in Mo.BULK_KEYS))
            c = gfmc.bulk_series_couplings(float(kv["x"]), float(kv["f"]))
        else:
            c = {k: float(kv[k]) for k in Mo.BULK_KEYS}
        return cl, Mo.bulk_model(cl, c)
    raise SystemExit(f"unknown model {m!r}")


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
            J = jpm if jpm is not None else float(kv.get("Jpm", "nan"))
            a = float(o["a"]) if "a" in o else G.default_monopole_a(J)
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
        J = abs(float(kv["Jpm"]))
        clp, pp = make_problem(kv, +J)
        _, pm = make_problem(kv, -J)
        gp = make_guide(kv.get("guide_plus", "monopole"), kv, +J)
        gm = make_guide(kv["guide_minus"], kv, -J)
        gamma = opts.pop("gamma", None)
        res = bracket(pp, pm, gp, gm, kv["out"], gamma=gamma or None, **opts)
        print(json.dumps(res, indent=1, default=str))
        return 0
    cl, p = make_problem(kv)
    if "node" in kv or "importance" in kv:
        g = G.Product(node=make_guide(kv["node"], kv), importance=make_guide(kv.get("importance", "uniform"), kv))
    else:
        g = make_guide(kv.get("guide", "uniform"), kv)
    if cmd == "plan":
        print(json.dumps(dry_run(p, g, **opts), indent=1, default=str))
        return 0
    if "out" not in kv:
        raise SystemExit("out=<run folder> is required")
    res = run(p, g, kv["out"], **opts)
    return 0 if res is not None or opts.get("stop_after") else 1


if __name__ == "__main__":
    sys.exit(main())
