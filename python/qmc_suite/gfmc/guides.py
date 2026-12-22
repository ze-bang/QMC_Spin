"""Guide wavefunctions for GFMC.

A guide is any object with
    label: str        recorded in the run manifest
    signed: bool      False: positive (exact GFMC on a sign-free model); True: its signs define the nodes (fixed node)
    log_psi(X)        X (M, N) int8 spins +-1 -> (M,) complex log|psi| + i*phase
and optionally log_ratios(X, sites, flips) -> (M, K) complex: log psi(x') - log psi(x) for K listed moves, where move k
of walker m flips the sites sites[m, k, :] (padding = N, a dummy site) by flips[m, k, :] (-1 flip, +1 keep).

Guides are written in the model's gauged basis (Model.gauge, docs/conventions.md): the physical trial state is
psi_T(x) = G(x) guide(x) with G(x) = prod_{i up} g_i. With the trivial gauge they are plain functions of S^z states.

Built in (local features, updated from small tables in the engine; bind(cluster) before calling log_psi):
    Uniform()                         psi = 1
    HexJastrow(alpha)                 exp(alpha F), F = number of flippable hexagons
    MonopolePenalty(a, b=0, sign=..)  exp(-(a/4) sum_t Q_t^2 - (b/4) sum_<t t'>_2 Q_t Q_t'), Q_t = sum of the four
                                      spins +-1 of tetrahedron t; sign 'trivial', 'U', 'dress' or 'Udress'
    LoopJastrow(beta)                 exp(sum_type beta_type F_type), beta = (hex, eight, chain, site)
    SignRule(kind)                    sign only: 'U' (-1)^{f.n}, 'dress' (-1)^{sum_t |Q_t|/4}, 'Udress' both
    g1 * g2                           product of guides (Combined)
    Product(node=G, importance=I)     the nodes (signs) and the fixed-node diagonal term from G, the walk from |I|
Adapters:
    CallableGuide(fn)                 any function X -> complex log psi (e.g. a Flax model.apply with its variables)
    TabulatedGuide(states, amps)      exact vectors on small Hilbert spaces (states: uint64 bit strings, bit i = up)
The suite never imports NetKet or project code: a network stays in its project, which passes the callable.
"""
from typing import Protocol, runtime_checkable

import numpy as np

from . import geometry as geo

FLIP, SQ, ABS, LIN, PROD = range(5)


@runtime_checkable
class Guide(Protocol):
    label: str
    signed: bool

    def log_psi(self, X):
        ...


def default_monopole_a(jpm: float) -> float:
    """The safe default monopole penalty a = min(0.5, 0.2 ln(1/|J±|)). The perturbative
    a = ln(1/|J±|)/2 decays faster than the true state away from the ice rule and makes the mixed estimator
    heavy-tailed (known case: 16 sites, J± = 0.1, where the heavy-tailed weights bias the energy upward at any walker
    number)."""
    return float(min(0.5, 0.2 * np.log(1.0 / abs(jpm))))


# ----------------------------------------------------------------------------------------------- bound features
class Features:
    """Local features phi_f(x) of kind FLIP (|S1| == length), SQ (S1^2), ABS (|S1|), LIN (S1) or PROD (S1 S2), with
    S1 = sum_p w1[f, p] x[sites[f, p]] (S2 with w2). log psi = sum_f c_f phi_f + i pi sum_f d_f phi_f. Each feature
    may belong to a guide parameter (param >= 0) with c_f = theta_param * cbase_f (Hellmann-Feynman gradients)."""

    def __init__(self, n, sites, w1, kind, c, d, w2=None, param=None, cbase=None, pnames=()):
        self.n = int(n)
        self.sites = np.asarray(sites, np.int64).reshape(len(kind), -1) if len(kind) else np.zeros((0, 1), np.int64)
        F, S = self.sites.shape
        self.w1 = np.asarray(w1, np.float64).reshape(F, S)
        self.w2 = np.zeros((F, S)) if w2 is None else np.asarray(w2, np.float64).reshape(F, S)
        self.kind = np.asarray(kind, np.int64).reshape(F)
        self.c = np.asarray(c, np.float64).reshape(F)
        self.d = np.asarray(d, np.float64).reshape(F)
        self.param = np.full(F, -1, np.int64) if param is None else np.asarray(param, np.int64).reshape(F)
        self.cbase = np.zeros(F) if cbase is None else np.asarray(cbase, np.float64).reshape(F)
        self.pnames = tuple(pnames)
        self.length = (self.w1 != 0).sum(1).astype(np.float64)

    @property
    def size(self):
        return len(self.kind)

    @staticmethod
    def empty(n):
        return Features(n, np.zeros((0, 1)), np.zeros((0, 1)), [], [], [])

    @staticmethod
    def concat(parts, n):
        parts = [p for p in parts if p.size]
        if not parts:
            return Features.empty(n)
        S = max(p.sites.shape[1] for p in parts)
        pad = lambda a, v: np.pad(a, ((0, 0), (0, S - a.shape[1])), constant_values=v)
        names, off, params = [], 0, []
        for p in parts:
            params.append(np.where(p.param >= 0, p.param + off, -1))
            names += list(p.pnames)
            off += len(p.pnames)
        return Features(n, np.concatenate([pad(p.sites, -1) for p in parts]),
                        np.concatenate([pad(p.w1, 0.0) for p in parts]), np.concatenate([p.kind for p in parts]),
                        np.concatenate([p.c for p in parts]), np.concatenate([p.d for p in parts]),
                        w2=np.concatenate([pad(p.w2, 0.0) for p in parts]), param=np.concatenate(params),
                        cbase=np.concatenate([p.cbase for p in parts]), pnames=names)

    def sums(self, X):
        """S1, S2 (M, F) for spins X (M, N) +-1 (numpy)."""
        X = np.asarray(X, np.float64)
        Xe = np.concatenate([X, np.zeros((len(X), 1))], 1)            # padding site -1 -> column N (weight 0 anyway)
        idx = np.where(self.sites >= 0, self.sites, self.n)
        g = Xe[:, idx]
        return (g * self.w1).sum(-1), (g * self.w2).sum(-1)

    @staticmethod
    def phi(kind, S1, S2, length):
        """Feature values from the sums (works for numpy and jax.numpy arrays)."""
        xp = _xp(S1)
        return xp.where(kind == FLIP, (xp.abs(S1) == length).astype(S1.dtype),
                        xp.where(kind == SQ, S1 * S1, xp.where(kind == ABS, xp.abs(S1),
                                                                xp.where(kind == LIN, S1, S1 * S2))))

    def values(self, X):
        S1, S2 = self.sums(X)
        return Features.phi(self.kind, S1, S2, self.length)

    def log_psi(self, X):
        v = self.values(X)
        return v @ self.c + 1j * np.pi * (v @ self.d)


def _xp(a):
    if isinstance(a, np.ndarray) or np.isscalar(a):
        return np
    import jax.numpy as jnp
    return jnp


# ----------------------------------------------------------------------------------------------- feature guides
class FeatureGuide:
    """A guide made of local features. Subclasses implement _features(cl) -> Features."""
    label = "feature"
    signed = False

    def __init__(self):
        self.bound = None
        self.cluster = None

    def bind(self, cl):
        self.bound = self._features(cl)
        self.cluster = cl
        return self

    def _features(self, cl):
        raise NotImplementedError

    def features(self, cl=None):
        if cl is not None and (self.bound is None or self.cluster is not cl):
            self.bind(cl)
        if self.bound is None:
            raise RuntimeError(f"guide {self.label} is not bound to a cluster: call bind(cluster) first")
        return self.bound

    def log_psi(self, X):
        return self.features().log_psi(np.asarray(X))

    def __mul__(self, other):
        return Combined(self, other)

    def params(self) -> dict:
        return {}


class Uniform(FeatureGuide):
    label = "uniform"
    signed = False

    def _features(self, cl):
        return Features.empty(cl.n)


class HexJastrow(FeatureGuide):
    """exp(alpha F), F = number of flippable hexagons (0.15 is optimal at any N for the ring
    model)."""
    signed = False

    def __init__(self, alpha):
        super().__init__()
        self.alpha = float(alpha)
        self.label = f"hexjastrow:{self.alpha:g}"

    def params(self):
        return {"alpha": self.alpha}

    def _features(self, cl):
        hx = geo.hexagons(cl)
        F = len(hx)
        w = np.tile(geo.alternating(6), (F, 1))
        return Features(cl.n, np.array(hx), w, [FLIP] * F, [self.alpha] * F, [0.0] * F, param=[0] * F,
                        cbase=[1.0] * F, pnames=("alpha",))


class LoopJastrow(FeatureGuide):
    """exp(sum_type beta_type F_type), F_type = flippable loops of class type, beta = (hex, eight, chain, site)."""
    signed = False

    def __init__(self, beta):
        super().__init__()
        self.beta = tuple(float(b) for b in beta)
        if len(self.beta) != 4:
            raise ValueError("LoopJastrow needs beta = (hex, eight, chain, site)")
        self.label = "loopjastrow:" + ",".join(f"{b:g}" for b in self.beta)

    def params(self):
        return dict(zip(("beta_" + c for c in geo.BULK_CLASSES), self.beta))

    def _features(self, cl):
        lps = geo.loops(cl, 10)
        sites, w, c, prm = [], [], [], []
        for p, cls in enumerate(geo.BULK_CLASSES):
            code = geo.BULK_CODE[cls]
            for s, t in lps:
                if t == code:
                    sites.append(list(s) + [-1] * (10 - len(s)))
                    w.append(list(geo.alternating(len(s))) + [0] * (10 - len(s)))
                    c.append(self.beta[p])
                    prm.append(p)
        F = len(sites)
        return Features(cl.n, np.array(sites), np.array(w), [FLIP] * F, c, [0.0] * F, param=prm, cbase=[1.0] * F,
                        pnames=tuple("beta_" + c for c in geo.BULK_CLASSES))


def _usign_features(cl, f):
    """(-1)^{f.n}, n_i = (1 + x_i)/2: up to a constant, phase pi sum_i (f_i/2) x_i."""
    idx = np.flatnonzero(np.asarray(f) % 2)
    k = len(idx)
    return Features(cl.n, idx.reshape(k, 1), np.ones((k, 1)), [LIN] * k, [0.0] * k, [0.5] * k)


def _dress_features(cl):
    """(-1)^{sum_t |Q_t| / 4}: phase pi sum_t |Q_t|/4 (sum_t |Q_t| is a multiple of 4 at even S^z_tot)."""
    T = np.asarray(cl.tets)
    k = len(T)
    return Features(cl.n, T, np.ones_like(T, float), [ABS] * k, [0.0] * k, [0.25] * k)


def _sign_order(order):
    """The U sign rule's column order: None (the suite's site order), "primitive_scan"
    (Cluster.site_order("primitive_scan")) or an explicit list of suite sites. Any other name is refused."""
    if isinstance(order, str) and order != "primitive_scan":
        raise ValueError(f"sign_order must be 'primitive_scan' or a list of suite sites (got {order!r})")
    return order


class SignRule(FeatureGuide):
    """Sign-only guide: 'U' (pi-flux rule (-1)^{f.n}; f from geometry.sign_rule_f with the given column order),
    'dress' ((-1)^{sum_t |Q_t|/4}, the monopole dressing), 'Udress' (both), or an explicit f vector."""
    signed = True

    def __init__(self, kind="U", f=None, order=None):
        super().__init__()
        if kind not in ("U", "dress", "Udress", "f"):
            raise ValueError("SignRule kind must be U, dress, Udress or f")
        self.kind, self.f, self.order = kind, (None if f is None else np.asarray(f, np.int64)), _sign_order(order)
        self.label = f"sign:{kind}" + (f":{self.order}" if isinstance(self.order, str) else "")

    def params(self):
        return {"sign": self.kind}

    def _features(self, cl):
        parts = []
        if self.kind in ("U", "Udress", "f"):
            f = self.f
            if f is None:
                order = cl.site_order(self.order) if isinstance(self.order, str) else self.order
                f = geo.sign_rule_f(cl, order)
            self.f_used = np.asarray(f)
            parts.append(_usign_features(cl, f))
        if self.kind in ("dress", "Udress"):
            parts.append(_dress_features(cl))
        return Features.concat(parts, cl.n)


class MonopolePenalty(FeatureGuide):
    """exp(-(a/4) sum_t Q_t^2 - (b/4) sum_<t,t'> Q_t Q_t') times a sign rule, Q_t
    the sum of the four spins (+-1) of tetrahedron t, <t,t'> second-neighbour tetrahedra (sharing a neighbouring tet,
    not a site), each pair once. Defaults: a from default_monopole_a(J±) (never the perturbative ln(1/J±)/2), b = 0.
    b != 0 (monopole-pair binding) makes monopole crystals: it is refused unless
    allow_pair_binding=True, and runs using it carry the flag 'pair-binding'."""

    def __init__(self, a, b=0.0, sign="trivial", allow_pair_binding=False, order=None):
        super().__init__()
        self.a, self.b, self.sign = float(a), float(b), sign
        if sign not in ("trivial", "U", "dress", "Udress"):
            raise ValueError("sign must be trivial, U, dress or Udress")
        if self.b != 0 and not allow_pair_binding:
            raise ValueError("MonopolePenalty b != 0 (monopole-pair binding) drives the walkers into monopole crystals "
                             "(a known failure of this guide); pass allow_pair_binding=True to use it anyway")
        self.signed = sign != "trivial"
        self.order = _sign_order(order)
        self.label = f"monopole:a={self.a:g}" + (f",b={self.b:g}" if self.b else "") + \
            ("" if sign == "trivial" else f",sign={sign}")

    def params(self):
        return {"a": self.a, "b": self.b, "sign": self.sign}

    def _features(self, cl):
        if cl.lattice != "pyrochlore":
            raise ValueError("MonopolePenalty needs a pyrochlore cluster")
        T = np.asarray(cl.tets)
        Nt = len(T)
        parts = [Features(cl.n, T, np.ones_like(T, float), [SQ] * Nt, [-self.a / 4] * Nt, [0.0] * Nt,
                          param=[0] * Nt, cbase=[-0.25] * Nt, pnames=("a",))]
        if self.b:
            _, d2 = geo.tet_neighbours(cl)
            pairs = sorted({(min(t, u), max(t, u)) for t in range(Nt) for u in d2[t]})
            k = len(pairs)
            sites = np.array([list(T[t]) + list(T[u]) for t, u in pairs])
            w1 = np.tile([1, 1, 1, 1, 0, 0, 0, 0], (k, 1)).astype(float)
            parts.append(Features(cl.n, sites, w1, [PROD] * k, [-self.b / 4] * k, [0.0] * k, w2=1.0 - w1,
                                  param=[0] * k, cbase=[-0.25] * k, pnames=("b",)))
        if self.sign != "trivial":
            parts.append(SignRule(self.sign, order=self.order).bind(cl).bound)
        return Features.concat(parts, cl.n)


class Combined(FeatureGuide):
    """Product of guides (sum of their log psi). Feature guides stay local; any callable part is evaluated whole."""

    def __init__(self, *guides):
        super().__init__()
        flat = []
        for g in guides:
            flat += list(g.guides) if isinstance(g, Combined) else [g]
        self.guides = flat
        self.signed = any(g.signed for g in flat)
        self.label = "*".join(g.label for g in flat)

    def params(self):
        out = {}
        for g in self.guides:
            out.update({f"{g.label}.{k}": v for k, v in (g.params() if hasattr(g, "params") else {}).items()})
        return out

    def _features(self, cl):
        bad = [g.label for g in self.guides if not isinstance(g, FeatureGuide)]
        if bad:
            raise ValueError(f"Combined guides must be feature guides (got {bad}); wrap callables in one CallableGuide")
        return Features.concat([g.bind(cl).bound for g in self.guides], cl.n)


class Product:
    """Separate node and importance guides: the signs and the fixed-node diagonal term
    |H_xy| psi_G(y)/psi_G(x) come from `node`, the walk (jump rates, local energy of the kept moves) from |importance|.
    E_FN depends on the guide only through its sign and its ratios across sign-violating moves, so this is the fixed
    node of `node`, sampled with a better importance function."""

    def __init__(self, node, importance):
        self.node, self.importance = node, importance
        self.signed = bool(node.signed)
        self.label = f"product(node={node.label},importance={importance.label})"

    def bind(self, cl):
        for g in (self.node, self.importance):
            if hasattr(g, "bind"):
                g.bind(cl)
        return self

    def log_psi(self, X):
        ln, li = np.asarray(self.node.log_psi(X)), np.asarray(self.importance.log_psi(X))
        return li.real + 1j * ln.imag

    def params(self):
        out = {}
        for role, g in (("node", self.node), ("importance", self.importance)):
            out.update({f"{role}.{k}": v for k, v in (g.params() if hasattr(g, "params") else {}).items()})
        return out


# ----------------------------------------------------------------------------------------------- adapters
class CallableGuide:
    """Wrap any function X (M, N) int8 +-1 -> complex log psi (log|psi| + i phase; a real output means a positive
    guide). Optional log_ratios(X, sites, flips) fast path (see the module docstring). The engine evaluates it on the
    move-applied configurations in chunks that fit the memory budget. A network enters this way: its project
    passes `lambda X: model.apply(variables, X)`; the suite imports neither NetKet nor project code."""

    def __init__(self, fn, signed=True, label="callable", log_ratios=None, params_hash=None):
        self.fn, self.signed, self.label = fn, bool(signed), label
        self.log_ratios = log_ratios
        self.params_hash = params_hash

    def bind(self, cl):
        return self

    def log_psi(self, X):
        return self.fn(X)

    def params(self):
        return {"params_hash": self.params_hash} if self.params_hash else {}


class TabulatedGuide:
    """Exact vector on a small Hilbert space: states (sorted or not) uint64 with bit i = site i up, amplitudes real.
    Configurations outside the table have psi = 0 (log psi = -inf): moves to them are never made."""

    def __init__(self, states, amps, label="tabulated"):
        states = np.asarray(states, np.uint64)
        o = np.argsort(states)
        self.states, self.amps = states[o], np.asarray(amps, np.float64)[o]
        self.signed = bool(np.any(self.amps < 0))
        self.label = label
        self.n_bits = None

    def bind(self, cl):
        self.n_bits = cl.n
        return self

    def log_psi(self, X):
        X = np.asarray(X)
        bits = ((X > 0).astype(np.uint64) << np.arange(X.shape[1], dtype=np.uint64)).sum(1, dtype=np.uint64)
        i = np.clip(np.searchsorted(self.states, bits), 0, len(self.states) - 1)
        hit = self.states[i] == bits
        a = np.where(hit, self.amps[i], 0.0)
        with np.errstate(divide="ignore"):
            return np.log(np.abs(a)) + 1j * np.pi * (a < 0)

    def params(self):
        return {"n_states": int(len(self.states))}


def roles(guide):
    """(importance, node) guides: the walk uses |importance|, the signs and the violating-move diagonal use node."""
    if isinstance(guide, Product):
        return guide.importance, guide.node
    return guide, guide
