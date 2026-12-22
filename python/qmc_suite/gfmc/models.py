"""What GFMC walks on: the moves (off-diagonal terms) and the diagonal of a model, in the model's gauged basis.

Every off-diagonal term of the suite's Model is a move that flips a fixed set of sites when they show a fixed pattern:
    hop  (i, j)      flips i, j if x_i = -x_j       (exchange; H_x'x = -t)
    loop (cyclic)    flips the loop if alternating  (loop flip; H_x'x = -K)
    hx   (i)         flips i                        (transverse field; H_x'x = -lambda)
so one move table serves the full XXZ ('exchange'), the ring and bulk models on the ice manifold ('loopflip') and
transverse fields. In the gauged basis (G(x) = prod_{i up} g_i) the element of move k is -amp_k with
amp_k = (physical amplitude) * prod_{s in move k} g_s. The diagonal is constant + sum zz J/4 x_i x_j + sum hz h/2 x_i
(x = +-1), plus, for the bulk model, the RK term V * (number of flippable hexagons).

The bulk effective model of quantum spin ice on the ice manifold has
environment-dependent amplitudes: hexagon K = Khex - c7 (nu - nu_mean), nu = flippable edge-sharing neighbour
hexagons before plus after the flip; eight-site K = a8 + b8 N_par, N_par = parallel inner bonds; ten-site chain Kchain
and site-sharing Ksite; RK V per flippable hexagon. bulk_model() takes these couplings as numbers (Jzz units; positive
= the zero-flux sign), so the suite does not carry the series resummation that produces them.
"""
import numpy as np

from . import geometry as geo
from .guides import FLIP, PROD, Features


class Problem:
    """Moves and diagonal of one model on one cluster (numpy tables; the engine moves them to the device)."""

    def __init__(self, cluster, model, label, extras=None):
        self.cluster, self.model, self.label = cluster, model, label
        self.n = n = cluster.n
        gauge = np.asarray(model.gauge, np.int64) if len(model.gauge) else np.ones(n, np.int64)
        self.gauge = gauge
        sites, pats, amp, kinds = [], [], [], []
        zi, zj, zJ, hi, hh = [], [], [], [], []
        for kind, objs, amps in model.terms:
            for s, a in zip(objs, amps):
                s = list(s)
                if kind == "zz":
                    zi.append(s[0]); zj.append(s[1]); zJ.append(a)
                elif kind == "hz":
                    hi.append(s[0]); hh.append(a)
                else:
                    if kind == "hop":
                        p = [1, -1]
                    elif kind == "hx":
                        p = [1]
                    elif kind == "loop":
                        p = list(geo.alternating(len(s)))
                    else:
                        raise ValueError(f"GFMC: unknown term kind {kind}")
                    g = int(np.prod(gauge[s]))
                    sites.append(s); pats.append(p); amp.append(float(a) * g); kinds.append(kind)
        if not sites:
            raise ValueError("model has no off-diagonal terms: nothing for GFMC to project")
        S = max(len(s) for s in sites)
        self.msites = np.array([s + [n] * (S - len(s)) for s in sites], np.int64)       # padding = dummy site n
        self.mpat = np.array([p + [0] * (S - len(p)) for p in pats], np.int64)
        self.mlen = (self.mpat != 0).sum(1).astype(np.float64)
        self.amp = np.array(amp, np.float64)
        self.mkind = np.array(kinds)
        self.zz = (np.array(zi, np.int64), np.array(zj, np.int64), np.array(zJ, np.float64))
        self.hz = (np.array(hi, np.int64), np.array(hh, np.float64))
        self.constant = float(model.constant)
        self.kinds = sorted(set(kinds))
        self.ice = set(self.kinds) == {"loop"}                 # loop flips only: the walk stays on the ice manifold
        self.sz_conserved = "hx" not in self.kinds
        # bulk-model extras: env amplitude features with per-move (feature, coef on phi(x), coef on phi(x')), RK term
        self.env = None                                        # (Features, list of lists of (f, cb, ca))
        self.rk = None                                         # (Features of hexagons, V)
        self.loop_class = None
        if extras:
            self.env = extras.get("env")
            self.rk = extras.get("rk")
            self.loop_class = extras.get("loop_class")
        self.hash = model.hash()

    @property
    def K(self):
        return len(self.amp)

    def diag_np(self, X):
        """V(x) for spins X (M, N) +-1 (numpy; the engine has its own jax version)."""
        X = np.asarray(X, np.float64)
        zi, zj, zJ = self.zz
        hi, hh = self.hz
        v = np.full(len(X), self.constant)
        if len(zJ):
            v += (X[:, zi] * X[:, zj]) @ zJ / 4.0
        if len(hh):
            v += X[:, hi] @ hh / 2.0
        if self.rk is not None:
            F, V = self.rk
            v += V * F.values(X).sum(1)
        return v

    def describe(self):
        return {"label": self.label, "n": self.n, "moves": self.K, "kinds": self.kinds, "model_hash": self.hash,
                "ice_manifold": bool(self.ice), "gauge_nontrivial": bool(np.any(self.gauge < 0)),
                "bulk_env": self.env is not None, "rk": None if self.rk is None else float(self.rk[1])}


# ----------------------------------------------------------------------------------------------- builders
def from_model(cluster, model, label=None):
    """Any suite Model (zz, hz, hop, hx, loop terms, constant, gauge)."""
    return Problem(cluster, model, label or f"model:{model.hash()}")


def pyrochlore_xxz(cluster, Jzz=1.0, *, Jpm, h=0.0):
    """Full-space pyrochlore XXZ: H = Jzz sum S^z S^z - J± sum (S+S- + h.c.) - h sum S^z.
    J± > 0 is stoquastic (exact GFMC); J± < 0 needs a signed guide (fixed node). J± has no default."""
    from .. import pyrochlore_xxz as px
    return Problem(cluster, px(cluster, Jzz, Jpm, h), f"pyrochlore_xxz:Jzz={Jzz:g},Jpm={Jpm:g}" + (f",h={h:g}" if h else ""))


def chain_heisenberg(L, Jz=1.0, Jxy=1.0, marshall=True):
    """Periodic XXZ chain H = sum Jz S^zS^z + Jxy (S^xS^x + S^yS^y) on chain:L=L; marshall=True sets the sublattice
    gauge (Marshall rotation) that makes Jxy > 0 sign-free on even L."""
    from .. import Cluster, xxz
    cl = Cluster.named(f"chain:L={L}")
    m = xxz(cl, 1, Jz, Jxy)
    if marshall:
        if L % 2:
            raise ValueError("the Marshall rotation needs even L")
        m.gauge = [1 if i % 2 == 0 else -1 for i in range(L)]
    return cl, Problem(cl, m, f"xxz_chain:L={L},Jz={Jz:g},Jxy={Jxy:g}" + (",marshall" if marshall else ""))


def ring_model(cluster, K=1.0, classes=("hex",)):
    """Ring-exchange model on the ice manifold: H = -K sum_loops (O + O^dag) over the contractible loops of the given
    classes ('hex', 'eight', 'chain', 'site'). K > 0 is the zero-flux (sign-free) side; K < 0 the pi-flux side, whose
    spectrum equals K > 0 under the sign rule U."""
    from .. import Model
    lps = geo.loops(cluster, 6 if set(classes) == {"hex"} else 10)
    codes = {geo.BULK_CODE[c] for c in classes}
    objs = [s for s, t in lps if t in codes]
    m = Model(cluster.n)
    m.add("loop", objs, [float(K)] * len(objs))
    return Problem(cluster, m, f"ring:K={K:g}" + ("" if set(classes) == {"hex"} else ",classes=" + "+".join(classes)))


BULK_KEYS = ("Khex", "c7", "nu_mean", "a8", "b8", "Kchain", "Ksite", "V")


def bulk_model(cluster, couplings, label=None):
    """Bulk effective model on the ice manifold (module docstring). couplings: dict with BULK_KEYS in Jzz units:
    hexagon amplitude Khex - c7 (nu - nu_mean); eight a8 + b8 N_par; Kchain; Ksite; RK V. At leading order in
    x = J±/Jzz, Khex = 12 x^3 (Hermele, Fisher and Balents 2004); every coupling is an input here."""
    from .. import Model
    c = {k: float(couplings[k]) for k in BULK_KEYS}
    lps = geo.loops(cluster, 10)
    hexes = [s for s, t in lps if t == geo.HEX]
    hid = {frozenset(h): k for k, h in enumerate(hexes)}
    nbr = geo.edge_sharing(hexes)
    objs, amps, cls = [], [], []
    env_moves = []
    # features of the env: hexagon flippability (0 .. Nh-1), then one PROD x_a x_b per eight-loop inner bond
    inner_sites, inner_w1, inner_w2 = [], [], []
    for cname in geo.BULK_CLASSES:
        code = geo.BULK_CODE[cname]
        for s, t in lps:
            if t != code:
                continue
            objs.append(s)
            cls.append(cname)
            if cname == "hex":
                k = hid[frozenset(s)]
                amps.append(c["Khex"] + c["c7"] * c["nu_mean"])
                env_moves.append([(j, -c["c7"], -c["c7"]) for j in nbr[k]])
            elif cname == "eight":
                inner = geo.eight_inner_bonds(cluster, s)
                if len(inner) != 2:
                    raise RuntimeError(f"eight-site loop {s} has {len(inner)} inner bonds, expected 2")
                amps.append(c["a8"] + c["b8"] * len(inner) / 2.0)
                lst = []
                for a, b in inner:
                    f = len(hexes) + len(inner_sites)
                    inner_sites.append([a, b]); inner_w1.append([1.0, 0.0]); inner_w2.append([0.0, 1.0])
                    lst.append((f, c["b8"] / 2.0, 0.0))
                env_moves.append(lst)
            elif cname == "chain":
                amps.append(c["Kchain"]); env_moves.append([])
            else:
                amps.append(c["Ksite"]); env_moves.append([])
    m = Model(cluster.n)
    m.add("loop", objs, amps)
    Nh = len(hexes)
    hexF = Features(cluster.n, np.array(hexes), np.tile(geo.alternating(6), (Nh, 1)), [FLIP] * Nh, [0.0] * Nh,
                    [0.0] * Nh)
    parts = [hexF]
    if inner_sites:
        k = len(inner_sites)
        parts.append(Features(cluster.n, np.array(inner_sites), np.array(inner_w1), [PROD] * k, [0.0] * k, [0.0] * k,
                              w2=np.array(inner_w2)))
    envF = Features.concat(parts, cluster.n)
    extras = {"env": (envF, env_moves), "rk": (hexF, c["V"]) if c["V"] else None, "loop_class": np.array(cls)}
    lab = label or ("bulk:" + ",".join(f"{k}={c[k]:.6g}" for k in BULK_KEYS))
    p = Problem(cluster, m, lab, extras)
    p.couplings = c
    return p

