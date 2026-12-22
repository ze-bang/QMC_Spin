"""Continuous-time GFMC engine with lattice fixed node (JAX, float64 weights).

Walker dynamics (Becca & Sorella 2017 ch. 8; no time-step error):
  for every move k of the walker's state x, t_k = amp_k(x) s_k A_I(x')/A_I(x), with amp_k the move's amplitude in the
  gauged basis (H_x'x = -amp_k), s_k = D(x')/D(x) the node guide's sign ratio and A_I the importance amplitude.
  t_k > 0: kept, the walker jumps at rate t_k. t_k < 0: sign-violating; it hops at rate gamma |t_k| and the diagonal
  gets (1 + gamma) |amp_k| A_G(x')/A_G(x) (A_G the node guide's amplitude; = |t_k| when node = importance), i.e. the
  walk samples H^gamma = H + (1 + gamma)(H_FN - H) (ten Haaf et al. 1995; gamma = 0: the standard fixed node).
  E_L(x) = V(x) - sum_{t>0} t - gamma sum_{t<0} |t| + (1 + gamma) sum_{t<0} |amp| A_G'/A_G, escape rate
  R = sum_{t>0} t + gamma sum_{t<0} |t|; while a walker sits at x for a time dt its log weight changes by
  -(E_L(x) - E_T) dt. Every dtau the M walkers are reconfigured (systematic resampling, fixed M).
On a sign-free model with a positive guide there are no violating moves and the result is exact.
"""
import numpy as np

from . import backend
from .guides import FeatureGuide, Features, TabulatedGuide, roles
from .tables import DeltaTable, FeatureSet


def _subset(f: Features, mask):
    mask = np.asarray(mask, bool)
    if not mask.any():
        return None
    out = Features(f.n, f.sites[mask], f.w1[mask], f.kind[mask], f.c[mask], f.d[mask], w2=f.w2[mask],
                   param=f.param[mask], cbase=f.cbase[mask], pnames=f.pnames)
    return out


def _jax_log_psi(g, n):
    """A JAX-traceable log psi for a callable-type guide."""
    jax = backend.jax_module()
    jnp = jax.numpy
    if isinstance(g, TabulatedGuide):
        st = jnp.asarray(g.states)
        amps = jnp.asarray(g.amps)
        sh = jnp.arange(n, dtype=jnp.uint64)

        def f(X):
            b = jnp.sum((X > 0).astype(jnp.uint64) << sh, axis=-1, dtype=jnp.uint64)
            i = jnp.clip(jnp.searchsorted(st, b), 0, st.shape[0] - 1)
            a = jnp.where(st[i] == b, amps[i], 0.0)
            return jnp.log(jnp.abs(a)) + 1j * jnp.pi * (a < 0)
        return f
    return g.fn if hasattr(g, "fn") else g.log_psi


class Engine:
    def __init__(self, problem, guide, walkers, dtau, gamma=0.0, kmax_margin=1.5, kv_margin=1.5,
                 mem_budget=2 << 30, device="auto", grad=False, callable_chunk=16384):
        if gamma < 0:
            raise ValueError("gamma must be >= 0 (gamma < 0 has a sign problem)")
        self.jax = jax = backend.jax_module()
        self.device = backend.select_device(device)
        self.platform = self.device.platform
        self.p, self.guide = problem, guide
        self.M, self.dtau, self.gamma = int(walkers), float(dtau), float(gamma)
        self.kmax_margin, self.kv_margin, self.mem_budget = kmax_margin, kv_margin, int(mem_budget)
        self.callable_chunk = int(callable_chunk)
        cl, n = problem.cluster, problem.n
        imp, node = roles(guide)
        for g in (imp, node):
            if hasattr(g, "bind"):
                g.bind(cl)
        self.imp, self.node = imp, node
        self.same = imp is node
        fi, fn_ = isinstance(imp, FeatureGuide), isinstance(node, FeatureGuide)
        self.call_imp = None if fi else _jax_log_psi(imp, n)
        self.call_node = None if fn_ else (self.call_imp if self.same else _jax_log_psi(node, n))
        # feature roles
        self.fsI = self.fsP = self.fsG = None
        if fi:
            Fi = imp.features(cl)
            s = _subset(Fi, Fi.c != 0)
            if s is not None:
                self.fsI = FeatureSet(s, n, {"c": s.c})
        if fn_:
            Fn = node.features(cl)
            s = _subset(Fn, Fn.d != 0)
            if s is not None:
                self.fsP = FeatureSet(s, n, {"d": s.d})
            if not self.same or grad:
                s = _subset(Fn, (Fn.c != 0) | ((Fn.param >= 0) & bool(grad)))   # keep parameters at 0 for gradients
                if s is not None:
                    self.fsG = FeatureSet(s, n, {"c": s.c})
        self.separate_G = (not self.same) or grad
        self.grad = bool(grad)
        if grad and (self.fsG is None or not len(self.fsG.pnames)):
            raise ValueError("grad needs a node guide with parameters (e.g. LoopJastrow, HexJastrow, MonopolePenalty)")
        if grad and self.gamma:
            raise ValueError("Hellmann-Feynman gradients are of E_FN: they need gamma = 0")
        ms, mp = problem.msites, problem.mpat
        self.tI = DeltaTable(self.fsI, ms, mp) if self.fsI else None
        self.tP = DeltaTable(self.fsP, ms, mp) if self.fsP else None
        self.tG = DeltaTable(self.fsG, ms, mp) if self.fsG else None
        self.fsE = self.tE = None
        if problem.env is not None:
            envF, lists = problem.env
            self.fsE = FeatureSet(envF, n)
            self.tE = DeltaTable(self.fsE, ms, mp, extra=lists)
        self.fsR = FeatureSet(problem.rk[0], n) if problem.rk is not None else None
        self.rkV = float(problem.rk[1]) if problem.rk is not None else 0.0
        self.Kc = self.Kv = None
        self._compiled = False

    # ------------------------------------------------------------------------------------------ sizing
    def _per_walker_elems(self, Kc, Kv):
        p, e = self.p, 0
        e += p.K * p.msites.shape[1] * 2                                     # validity gather
        for fs in (self.fsI, self.fsP, self.fsG, self.fsE, self.fsR):
            if fs is not None:
                e += fs.sites.size * 2                                         # feature sums
        for t, k in ((self.tI, Kc), (self.tP, Kc), (self.tE, Kc), (self.tG, Kv if self.separate_G else Kc)):
            if t is not None:
                e += 8 * k * t.Kf * t.Ssh + 6 * k * t.Kf                      # gathers and temporaries
        if self.call_imp is not None or self.call_node is not None:
            e += 2 * Kc * (p.n + 1)
        return e + 16 * Kc

    def size(self, X0):
        """Candidate caps from the starting walkers (margin x the largest count seen + 8): Kc moves per walker, Kv
        violating moves per walker (separate node guide). Exceeding them mid-run stops the run with a message."""
        p = self.p
        X = np.asarray(X0, np.float32)
        cmax = 0
        for i in range(0, len(X), 128):
            Xe = np.concatenate([X[i:i + 128], np.ones((len(X[i:i + 128]), 1), np.float32)], 1)
            cmax = max(cmax, int((np.abs((Xe[:, p.msites] * p.mpat).sum(-1)) == p.mlen).sum(1).max()))
        self.Kc = int(min(p.K, np.ceil(self.kmax_margin * cmax) + 8))
        if self.separate_G:
            self.Kv = self.Kc                       # refined after compile from the violating counts
        per = self._per_walker_elems(self.Kc, self.Kv or 0)
        self.mc = int(max(1, min(self.M, self.mem_budget // (8 * per))))
        return {"K": p.K, "Kc": self.Kc, "initial_max_valid": cmax, "per_walker_bytes": 8 * per,
                "walker_chunk": self.mc, "chunks": -(-self.M // self.mc)}

    def memory_report(self):
        rep = {"walkers": self.M, "moves": self.p.K, "Kc": self.Kc, "Kv": self.Kv, "walker_chunk": self.mc,
               "per_walker_bytes": 8 * self._per_walker_elems(self.Kc, self.Kv or 0),
               "budget_bytes": self.mem_budget, "device": self.platform}
        for name, t, fs in (("importance", self.tI, self.fsI), ("sign", self.tP, self.fsP), ("node", self.tG, self.fsG),
                            ("env", self.tE, self.fsE)):
            if t is not None:
                rep[f"{name}_features"] = fs.F
                rep[f"{name}_Kf"], rep[f"{name}_Ssh"] = t.Kf, t.Ssh
        rep["peak_estimate_bytes"] = rep["per_walker_bytes"] * self.mc + 64 * self.M * (self.p.n + 8)
        return rep

    # ------------------------------------------------------------------------------------------ kernels
    def compile(self, X0, ET=None, Kv=None, mc=None):
        """Build the jitted kernels. Kv and mc (walker chunk) are fixed when given (resume from a checkpoint)."""
        jax = self.jax
        jnp = jax.numpy
        if self.Kc is None:
            self.size(X0)
        p = self.p
        n, M = p.n, self.M
        dev = lambda a: jax.device_put(jnp.asarray(a), self.device)
        msites, mpat, mlen, amp0 = dev(p.msites.astype(np.int32)), dev(p.mpat.astype(np.float32)), \
            dev(p.mlen.astype(np.float32)), dev(p.amp)
        mflip = dev(np.where(p.mpat != 0, -1.0, 1.0).astype(np.float32))
        zi, zj, zJ = (dev(a) for a in p.zz)
        hi, hh = (dev(a) for a in p.hz)
        const, gamma, rkV = p.constant, self.gamma, self.rkV
        K, Kc = p.K, self.Kc
        compact = Kc < K

        def put_fs(fs):
            if fs is None:
                return None
            d = dict(sites=dev(fs.sites), w1=dev(fs.w1), w2=dev(fs.w2), kind=dev(fs.kind), length=dev(fs.length),
                     param=dev(fs.param), cbase=dev(fs.cbase))
            d.update({k: dev(v) for k, v in fs.coef.items()})
            return d

        def put_t(t):
            if t is None:
                return None
            return dict(AF=dev(t.AF), SS=dev(t.SS), SW1=dev(t.SW1), SW2=dev(t.SW2), EB=dev(t.EB), EA=dev(t.EA),
                        FULL=dev(t.FULL))

        FI, FP, FG, FE, FR = (put_fs(x) for x in (self.fsI, self.fsP, self.fsG, self.fsE, self.fsR))
        TI, TP, TG, TE = (put_t(x) for x in (self.tI, self.tP, self.tG, self.tE))
        call_imp, call_node, same, sepG = self.call_imp, self.call_node, self.same, self.separate_G
        cchunk = self.callable_chunk

        def phi(kind, S1, S2, length):
            return jnp.where(kind == 0, (jnp.abs(S1) == length).astype(S1.dtype),
                             jnp.where(kind == 1, S1 * S1, jnp.where(kind == 2, jnp.abs(S1),
                                                                     jnp.where(kind == 3, S1, S1 * S2))))

        def sums(F, Xe):
            g = Xe[:, F["sites"]]                                         # (m, F+1, S)
            return (g * F["w1"]).sum(-1), (g * F["w2"]).sum(-1)

        def gather(A, idx):                                               # A (m, X), idx (m, ...) -> A[m, idx]
            m = idx.shape[0]
            return jnp.take_along_axis(A, idx.reshape(m, -1), axis=1).reshape(idx.shape)

        def role_delta(F, T, S, Xe, mv):
            S1, S2 = S
            AF = T["AF"][mv]                                              # (m, k, Kf)
            ss = T["SS"][mv]                                              # (m, k, Kf, Ssh)
            xs = gather(Xe, ss)
            s1, s2 = gather(S1, AF), gather(S2, AF)
            full = T["FULL"][mv] > 0
            dS1 = jnp.where(full, -2.0 * s1, -2.0 * (T["SW1"][mv] * xs).sum(-1))
            dS2 = jnp.where(full, -2.0 * s2, -2.0 * (T["SW2"][mv] * xs).sum(-1))
            kind, ln = F["kind"][AF], F["length"][AF]
            return AF, phi(kind, s1, s2, ln), phi(kind, s1 + dS1, s2 + dS2, ln)

        def call_ratio(fn, Xe, mv):
            """log psi(x') - log psi(x) (complex) for the candidate moves, evaluated in chunks of configurations."""
            m, k = mv.shape
            s, f = msites[mv], mflip[mv]
            lp0 = fn(Xe[:, :n].astype(jnp.int8))
            wc = max(1, min(m, cchunk // max(1, k)))
            nb = -(-m // wc)
            pad = nb * wc - m
            r = lambda Z: jnp.pad(Z, ((0, pad),) + ((0, 0),) * (Z.ndim - 1)).reshape((nb, wc) + Z.shape[1:])
            a1 = jnp.arange(wc)[:, None, None]
            a2 = jnp.arange(k)[None, :, None]

            def one(args):
                xe, ss, ff = args
                xf = jnp.broadcast_to(xe[:, None, :], (wc, k, n + 1)).at[a1, a2, ss].multiply(ff)
                return fn(xf[..., :n].reshape(-1, n).astype(jnp.int8)).reshape(wc, k)

            lpf = jax.lax.map(one, (r(Xe), r(s), r(f))).reshape(nb * wc, k)[:m]
            return lpf, lp0

        def evaluate(Xe):
            m = Xe.shape[0]
            pv = (Xe[:, msites] * mpat).sum(-1)                           # (m, K)
            valid = jnp.abs(pv) == mlen
            cnt = valid.sum(1)
            if compact:
                mv = jnp.argsort(~valid, axis=1, stable=True)[:, :Kc].astype(jnp.int32)
                cvalid = jnp.take_along_axis(valid, mv, 1)
            else:
                mv = jnp.broadcast_to(jnp.arange(K, dtype=jnp.int32), (m, K))
                cvalid = valid
            amp = amp0[mv]
            if TE is not None:
                AF, pb, pa = role_delta(FE, TE, sums(FE, Xe), Xe, mv)
                amp = amp + (TE["EB"][mv] * pb + TE["EA"][mv] * pa).sum(-1)
            lrI = jnp.zeros(mv.shape)
            sgn = jnp.ones(mv.shape)
            lrN = None
            if TI is not None:
                AF, pb, pa = role_delta(FI, TI, sums(FI, Xe), Xe, mv)
                lrI = (FI["c"][AF] * (pa - pb)).sum(-1)
            if TP is not None:
                AF, pb, pa = role_delta(FP, TP, sums(FP, Xe), Xe, mv)
                dph = (FP["d"][AF] * (pa - pb)).sum(-1)
                sgn = jnp.where(jnp.cos(jnp.pi * dph) > 0, 1.0, -1.0)
            if call_imp is not None:
                lpf, lp0 = call_ratio(call_imp, Xe, mv)
                lrI = jnp.real(lpf) - jnp.real(lp0)[:, None]
                cvalid = cvalid & jnp.isfinite(lrI)
                lrI = jnp.where(cvalid, lrI, 0.0)
                if same:
                    sgn = jnp.sign(jnp.cos(jnp.imag(lpf))) * jnp.sign(jnp.cos(jnp.imag(lp0)))[:, None]
                    lrN = lrI
            if call_node is not None and not same:
                lpf, lp0 = call_ratio(call_node, Xe, mv)
                sgn = jnp.sign(jnp.cos(jnp.imag(lpf))) * jnp.sign(jnp.cos(jnp.imag(lp0)))[:, None]
                lrN = jnp.real(lpf) - jnp.real(lp0)[:, None]
                cvalid = cvalid & jnp.isfinite(lrN)
                lrN = jnp.where(cvalid, lrN, 0.0)
            sa = amp * sgn
            t = jnp.where(cvalid, sa * jnp.exp(lrI), 0.0)
            good = cvalid & (sa > 0)
            viol = cvalid & (sa < 0)
            vcnt = viol.sum(1)
            if sepG:
                if Kv < Kc:
                    vord = jnp.argsort(~viol, axis=1, stable=True)[:, :Kv]
                else:
                    vord = jnp.broadcast_to(jnp.arange(Kc), viol.shape)
                vv = jnp.take_along_axis(viol, vord, 1)
                mvv = jnp.take_along_axis(mv, vord, 1)
                ampv = jnp.abs(jnp.take_along_axis(amp, vord, 1))
                if lrN is not None:
                    lrG = jnp.take_along_axis(lrN, vord, 1)
                elif TG is not None:
                    AF, pb, pa = role_delta(FG, TG, sums(FG, Xe), Xe, mvv)
                    lrG = (FG["c"][AF] * (pa - pb)).sum(-1)
                else:
                    lrG = jnp.zeros(mvv.shape)
                vterm = jnp.where(vv, ampv * jnp.exp(lrG), 0.0)
            else:
                vterm = jnp.where(viol, -t, 0.0)
            vadd = vterm.sum(1)
            tp = jnp.where(good, t, 0.0).sum(1)
            tv = jnp.where(viol, -t, 0.0).sum(1)
            rates = jnp.where(good, t, jnp.where(viol, gamma * (-t), 0.0))
            V = jnp.full((m,), const)
            if zJ.shape[0]:
                V = V + (Xe[:, zi] * Xe[:, zj]) @ zJ / 4.0
            if hh.shape[0]:
                V = V + Xe[:, hi] @ hh / 2.0
            if FR is not None:
                S1, _ = sums(FR, Xe)
                V = V + rkV * (jnp.abs(S1[:, :-1]) == FR["length"][:-1]).sum(1)
            EL = V - tp - gamma * tv + (1.0 + gamma) * vadd
            return dict(mv=mv, rates=rates, R=rates.sum(1), EL=EL, cnt=cnt, vcnt=vcnt, vadd=vadd, tp=tp)

        if mc is not None:
            self.mc = int(mc)
        mc = self.mc

        def evaluate_all(Xe):
            m = Xe.shape[0]
            if mc >= m:
                return evaluate(Xe)
            nb = -(-m // mc)
            pad = nb * mc - m
            Xp = jnp.pad(Xe, ((0, pad), (0, 0)), constant_values=1.0).reshape(nb, mc, n + 1)
            out = jax.lax.map(evaluate, Xp)
            return jax.tree_util.tree_map(lambda a: a.reshape((nb * mc,) + a.shape[2:])[:m], out)

        fixed_Kv = Kv
        Kv = self.Kc if fixed_Kv is None else int(fixed_Kv)
        self._evaluate = jax.jit(evaluate_all)
        if sepG and fixed_Kv is None:
            X = jnp.asarray(np.concatenate([np.asarray(X0, np.float32), np.ones((len(X0), 1), np.float32)], 1))
            vmax = int(np.max(np.asarray(self._evaluate(jax.device_put(X, self.device))["vcnt"])))
            Kv = int(min(Kc, np.ceil(self.kv_margin * vmax) + 8))
            per = self._per_walker_elems(self.Kc, Kv)
            if mc is None:
                self.mc = mc = int(max(1, min(self.M, self.mem_budget // (8 * per))))
            self._evaluate = jax.jit(evaluate_all)
        self.Kv = Kv if sepG else None

        def interval(Xe, key, ET):
            m = Xe.shape[0]
            ar = jnp.arange(m)

            def cond(c):
                return jnp.any(c[1] > 0)

            def body(c):
                Xe, tr, logw, key, nev, cmax, vmax = c
                key, k1, k2 = jax.random.split(key, 3)
                ev = evaluate_all(Xe)
                R = ev["R"]
                tj = -jnp.log(jax.random.uniform(k1, (m,), jnp.float64, minval=1e-300)) / jnp.where(R > 0, R, 1.0)
                tj = jnp.where(R > 0, tj, jnp.inf)
                active = tr > 0
                dt = jnp.where(active, jnp.minimum(tj, tr), 0.0)
                logw = logw - (ev["EL"] - ET) * dt
                jump = active & (tj < tr)
                cs = jnp.cumsum(ev["rates"], axis=1)                     # choose a move with probability rate/R
                u = jax.random.uniform(k2, (m,), jnp.float64) * cs[:, -1]
                ch = jnp.minimum((cs <= u[:, None]).sum(1), cs.shape[1] - 1)
                k = ev["mv"][ar, ch]
                Xn = Xe.at[ar[:, None], msites[k]].multiply(mflip[k])
                Xe = jnp.where(jump[:, None], Xn, Xe)
                tr = jnp.where(jump, tr - tj, 0.0)
                return (Xe, tr, logw, key, nev + 1, jnp.maximum(cmax, ev["cnt"].max().astype(jnp.int32)),
                        jnp.maximum(vmax, ev["vcnt"].max().astype(jnp.int32)))

            z = jnp.zeros((), jnp.int32)
            c = (Xe, jnp.full((m,), self.dtau, jnp.float64), jnp.zeros(m, jnp.float64), key, z, z, z)
            Xe, _, logw, key, nev, cmax, vmax = jax.lax.while_loop(cond, body, c)
            ev = evaluate_all(Xe)
            return dict(Xe=Xe, logw=logw, EL=ev["EL"], nev=nev, cmax=jnp.maximum(cmax, ev["cnt"].max()),
                        vmax=jnp.maximum(vmax, ev["vcnt"].max()), vadd=ev["vadd"], tp=ev["tp"], cnt=ev["cnt"])

        def reconfigure(Xe, logw, key):
            m = Xe.shape[0]
            lse = jax.scipy.special.logsumexp(logw)
            cdf = jnp.cumsum(jnp.exp(logw - lse))
            u = (jnp.arange(m) + jax.random.uniform(key)) / m
            idx = jnp.clip(jnp.searchsorted(cdf, u), 0, m - 1)
            return Xe[idx], lse - jnp.log(m), idx

        self._interval = jax.jit(interval)
        self._reconfigure = jax.jit(reconfigure)
        if self.grad:
            def grad_obs(Xe):
                """d vadd / d theta_p (m, P): sum over violating moves of |amp| A_G'/A_G d log(A_G'/A_G)/d theta_p.
                Its pure expectation is the Hellmann-Feynman gradient dE_FN/d theta (only H_FN's diagonal depends on
                the node guide's amplitude)."""
                pv = (Xe[:, msites] * mpat).sum(-1)
                valid = jnp.abs(pv) == mlen
                if compact:
                    mv = jnp.argsort(~valid, axis=1, stable=True)[:, :Kc].astype(jnp.int32)
                    cvalid = jnp.take_along_axis(valid, mv, 1)
                else:
                    mv = jnp.broadcast_to(jnp.arange(K, dtype=jnp.int32), valid.shape)
                    cvalid = valid
                amp = amp0[mv]
                if TE is not None:
                    AF, pb, pa = role_delta(FE, TE, sums(FE, Xe), Xe, mv)
                    amp = amp + (TE["EB"][mv] * pb + TE["EA"][mv] * pa).sum(-1)
                sgn = jnp.ones(mv.shape)
                if TP is not None:
                    AF, pb, pa = role_delta(FP, TP, sums(FP, Xe), Xe, mv)
                    sgn = jnp.where(jnp.cos(jnp.pi * (FP["d"][AF] * (pa - pb)).sum(-1)) > 0, 1.0, -1.0)
                viol = cvalid & (amp * sgn < 0)
                AF, pb, pa = role_delta(FG, TG, sums(FG, Xe), Xe, mv)
                dphi = pa - pb
                vterm = jnp.where(viol, jnp.abs(amp) * jnp.exp((FG["c"][AF] * dphi).sum(-1)), 0.0)
                prm, cb = FG["param"][AF], FG["cbase"][AF]
                return jnp.stack([(vterm * (jnp.where(prm == q, cb, 0.0) * dphi).sum(-1)).sum(1)
                                  for q in range(len(self.fsG.pnames))], 1)

            self._grad_obs = jax.jit(grad_obs)
        self._compiled = True
        Xd = self.to_device(X0)
        ev = self._evaluate(Xd)
        self.ET = float(np.mean(np.asarray(ev["EL"]))) if ET is None else float(ET)
        return self.ET

    # ------------------------------------------------------------------------------------------ helpers
    def to_device(self, X):
        jnp = self.jax.numpy
        X = np.asarray(X, np.float32)
        return self.jax.device_put(jnp.asarray(np.concatenate([X, np.ones((len(X), 1), np.float32)], 1)), self.device)

    def local(self, X):
        """Local energies and diagnostics of configurations X (numpy, for tests)."""
        ev = self._evaluate(self.to_device(X))
        return {k: np.asarray(v) for k, v in ev.items()}

    def interval(self, Xe, key):
        return self._interval(Xe, key, self.ET)

    def reconfigure(self, Xe, logw, key):
        return self._reconfigure(Xe, logw, key)

    def grad_obs(self, Xe):
        return self._grad_obs(Xe)

    @property
    def grad_names(self):
        return list(self.fsG.pnames) if self.grad else []
