"""Transverse-field Ising models: model and measurement builders, exact
references and the disorder average of qmc-tfim runs.

Exact references, all in the engine's units (E per site, M as IsingMeasure defines it):
- exact_thermo: dense ED of any zz/hz/hx model with N <= 14 (E, C, M, dMdT, bond classes, <S^z>, <S^x> per group);
- jw_open_chain: the open chain H = sum J_i S^z_i S^z_i+1 - sum Delta_i S^x_i by Jordan-Wigner (any N, any couplings);
- free_spins: J = h = 0, H = -sum Delta_i S^x_i (two-level Schottky), per realization or averaged over a distribution;
- kagome_ice_states: exact count of the [111] kagome-ice states of a pyrochlore cluster (perfect matchings).
"""
import csv
import json
import math
import os

import numpy as np

from . import IsingMeasure, IsingTables, Model, SseIsing, Rng


def chain_tfim(J, delta, h=0.0, periodic=False):
    """Chain H = sum J_i S^z_i S^z_i+1 - h sum S^z_i - sum Delta_i S^x_i (J, delta: lists or scalars)."""
    delta = np.atleast_1d(np.asarray(delta, float))
    n = len(delta)
    nb = n if periodic else n - 1
    J = np.broadcast_to(np.asarray(J, float), (nb,))
    m = Model(n)
    m.add("zz", [[i, (i + 1) % n] for i in range(nb)], [float(x) for x in J])
    if h:
        m.add("hz", [[i] for i in range(n)], [-float(h)] * n)
    m.add("hx", [[i] for i in range(n)], [float(d) / 2 for d in delta])
    return m


def _model_arrays(model):
    n = model.n
    zz, hz, lam = [], np.zeros(n), np.zeros(n)
    for kind, sites, amps in model.terms:
        for s, a in zip(sites, amps):
            if kind == "zz":
                zz.append((s[0], s[1], a))
            elif kind == "hz":
                hz[s[0]] += a
            elif kind == "hx":
                lam[s[0]] += a
            else:
                raise ValueError(f"not a transverse-field Ising term: {kind}")
    return zz, hz, lam


def exact_thermo(model, Ts, measure=None):
    """Dense ED of a zz/hz/hx model (N <= 14): dict of arrays over Ts with E, C (per site), M, dMdT, E<class>,
    Sz<group>, Sx<group>, Ex, using the same IsingMeasure conventions (defaults) as the engine."""
    tab = IsingTables(model, [], measure if measure is not None else IsingMeasure())
    ms = tab.measure
    n = model.n
    if n > 14:
        raise ValueError("exact_thermo is for N <= 14")
    zz, hz, lam = _model_arrays(model)
    states = np.arange(1 << n, dtype=np.int64)
    bits = ((states[:, None] >> np.arange(n)) & 1).astype(float)
    s = bits - 0.5                                          # S^z per site
    H = np.zeros((1 << n, 1 << n))
    diag = s @ hz + model.constant
    cls = np.zeros((1 << n, len(ms.class_names)))
    zzc = list(ms.zzclass) if len(ms.zzclass) else [0] * len(zz)
    for (i, j, J), c in zip(zz, zzc):
        e = J * s[:, i] * s[:, j]
        diag = diag + e
        cls[:, c] += e
    H[states, states] = diag
    for i in range(n):
        if lam[i]:
            H[states, states ^ (1 << i)] += -lam[i]
    E, V = np.linalg.eigh(H)
    P = V ** 2
    mw = np.asarray(ms.mw)
    Mdiag = s @ mw / ms.mnorm
    Mn = P.T @ Mdiag
    clsn = P.T @ cls / ms.cnorm
    grp = np.asarray(ms.group)
    G = len(ms.group_names)
    szn = np.stack([P.T @ s[:, grp == g].sum(1) / max(1, (grp == g).sum()) for g in range(G)], 1)
    sxn = np.zeros((len(E), G))
    for i in range(n):
        if lam[i]:
            sx = 0.5 * np.einsum("an,an->n", V, V[states ^ (1 << i)])
            sxn[:, grp[i]] += sx / (grp == grp[i]).sum()
    exn = np.zeros(len(E))
    exg = np.zeros((len(E), G))
    for i in range(n):
        if lam[i]:
            x = -2 * lam[i] * 0.5 * np.einsum("an,an->n", V, V[states ^ (1 << i)])
            exn += x / n
            exg[:, grp[i]] += x / (grp == grp[i]).sum()
    out = {k: [] for k in ["T", "E", "C", "M", "dMdT", "Ex"] + ["E" + c for c in ms.class_names]
           + ["Sz" + g for g in ms.group_names] + ["Sx" + g for g in ms.group_names]
           + ["Ex" + g for g in ms.group_names]}
    for T in Ts:
        w = np.exp(-(E - E[0]) / T)
        w /= w.sum()
        e1, e2 = w @ E, w @ E ** 2
        m1 = w @ Mn
        out["T"].append(T)
        out["E"].append(e1 / n)
        out["C"].append((e2 - e1 ** 2) / T ** 2 / n)
        out["M"].append(m1)
        out["dMdT"].append((w @ (Mn * E) - m1 * e1) / T ** 2)
        out["Ex"].append(w @ exn)
        for k, c in enumerate(ms.class_names):
            out["E" + c].append(w @ clsn[:, k])
        for g, gn in enumerate(ms.group_names):
            out["Sz" + gn].append(w @ szn[:, g])
            out["Sx" + gn].append(w @ sxn[:, g])
            out["Ex" + gn].append(w @ exg[:, g])
    return {k: np.asarray(v) for k, v in out.items()}


def jw_open_chain(J, delta, Ts):
    """Exact E and C per site of the open chain H = sum_i J_i S^z_i S^z_i+1 - sum_i Delta_i S^x_i (no longitudinal
    field), by Jordan-Wigner: in Pauli form -sum (J_i/4)(-1) s^z s^z ... -> free fermions with energies
    eps_k = 2 * singular values of the bidiagonal matrix B (B_ii = Delta_i/2, B_i,i+1 = J_i/4)."""
    delta = np.asarray(delta, float)
    n = len(delta)
    J = np.broadcast_to(np.asarray(J, float), (n - 1,))
    B = np.diag(delta / 2) + np.diag(np.abs(J) / 4, 1)
    eps = 2 * np.linalg.svd(B, compute_uv=False)
    E, C = [], []
    for T in np.atleast_1d(Ts):
        x = eps / (2 * T)
        E.append(-np.sum(eps / 2 * np.tanh(x)) / n)
        C.append(np.sum(x ** 2 * sech2(x)) / n)
    return np.asarray(E), np.asarray(C)


def jw_open_chain_x(J, delta, Ts):
    """<X>/N with X = sum_i (S+_i + S-_i) = 2 sum_i S^x_i for the open chain of jw_open_chain, uniform Delta:
    <sum S^x> = -dF/dDelta, F = -T sum_k ln(2 cosh(eps_k / 2T)), and d eps_k / d Delta = sum_i u_ki v_ki from the
    singular vectors of B (B_ii = Delta/2), so <X>/N = (1/N) sum_k tanh(eps_k / 2T) sum_i u_ki v_ki."""
    delta = np.asarray(delta, float)
    n = len(delta)
    if np.ptp(delta) != 0:
        raise ValueError("jw_open_chain_x: uniform Delta only")
    J = np.broadcast_to(np.asarray(J, float), (n - 1,))
    B = np.diag(delta / 2) + np.diag(np.abs(J) / 4, 1)
    U, sv, Vt = np.linalg.svd(B)
    eps = 2 * sv
    deps = np.einsum("ik,ki->k", U, Vt)              # sum_i U_ik Vt_ki = d eps_k / d Delta
    return np.array([np.sum(np.tanh(eps / (2 * T)) * deps) / n for T in np.atleast_1d(Ts)])


def sech2(x):
    """sech^2 without overflow."""
    e = np.exp(-2 * np.abs(x))
    return 4 * e / (1 + e) ** 2


def free_spins(delta, Ts):
    """J = h = 0: E, C per site and <S^x> per site of H = -sum Delta_i S^x_i (E is also the transverse energy)."""
    d = np.abs(np.asarray(delta, float))
    E, C, X = [], [], []
    for T in np.atleast_1d(Ts):
        x = d / (2 * T)
        E.append(-np.mean(d / 2 * np.tanh(x)))
        C.append(np.mean(x ** 2 * sech2(x)))
        X.append(np.mean(np.sign(delta) * 0.5 * np.tanh(x)))
    return np.asarray(E), np.asarray(C), np.asarray(X)


def halflorentz_average(f, W, cutoff, n=200001):
    """Average of f(Delta) over P(D) = 2W / [pi (D^2 + W^2)] on [0, cutoff] (renormalized), by the inverse CDF
    on a midpoint grid in u (smooth integrand)."""
    u = (np.arange(n) + 0.5) / n
    D = W * np.tan(u * np.arctan(cutoff / W))
    return np.mean(f(D), axis=-1)


def kagome_ice_states(cluster):
    """Number of pyrochlore ice states with every sublattice-0 spin fixed (kagome ice, [111] field): each
    tetrahedron needs exactly one kagome site that is flipped against its sublattice-0 partner's, i.e. perfect
    matchings of tetrahedra by kagome sites. Exact count by backtracking (fine up to L = 2)."""
    tets = [list(t) for t in cluster.tets]
    sub = list(cluster.sub)
    st = [[] for _ in range(cluster.n)]
    for k, t in enumerate(tets):
        for x in t:
            st[x].append(k)
    used = [False] * len(tets)
    kag = [[x for x in t if sub[x] != 0] for t in tets]

    def rec(k):
        while k < len(tets) and used[k]:
            k += 1
        if k == len(tets):
            return 1
        tot = 0
        for x in kag[k]:
            other = [t for t in st[x] if t != k]
            if len(other) != 1 or used[other[0]]:
                continue
            used[k] = used[other[0]] = True
            tot += rec(k + 1)
            used[k] = used[other[0]] = False
        return tot

    return rec(0)


# ------------------------------------------------------------------------------------------------------------------
def simulate(model, Ts, sweeps, therm, seed=1, plaquettes=(), measure=None, pt=True, tet_pairs=True, eps=0.0,
             nblocks=32):
    """In-process run (tests and small checks): replica exchange over Ts like qmc-tfim. Returns dict of
    (mean, error) arrays over Ts, errors from nblocks blocks (jackknife for C and dMdT)."""
    tab = IsingTables(model, [list(p) for p in plaquettes], measure if measure is not None else IsingMeasure(), eps,
                      tet_pairs)
    names = tab.obs_names()
    Ts = np.sort(np.asarray(Ts, float))
    reps = [SseIsing(tab, 1 / T) for T in Ts]
    rngs = [Rng(seed, k) for k in range(len(Ts))]
    ptr = Rng(seed, 0xFFFFF)
    for r, g in zip(reps, rngs):
        r.randomize(g)
    nobs = len(names)
    data = [[] for _ in Ts]
    for step in range(therm + sweeps):
        for k, (r, g) in enumerate(zip(reps, rngs)):
            r.sweep(g)
            if step >= therm:
                data[k].append(r.measure())
        if pt:
            for k in range(step & 1, len(Ts) - 1, 2):
                lr = (reps[k].n - reps[k + 1].n) * math.log(reps[k + 1].beta / reps[k].beta)
                if lr >= 0 or ptr.uniform() < math.exp(lr):
                    reps[k].swap_config(reps[k + 1])
    for r in reps:
        assert r.check() == "", r.check()
    out = {k: (np.zeros(len(Ts)), np.zeros(len(Ts))) for k in names + ["C", "dMdT"]}
    N = model.n
    iN, iN2, iM, iMn = (names.index(k) for k in ("n", "n2", "M", "Mn"))
    for k, T in enumerate(Ts):
        x = np.asarray(data[k]).reshape(-1, nobs)
        per = len(x) // nblocks
        blk = x[: per * nblocks].reshape(nblocks, per, nobs).mean(1)
        for o, nm in enumerate(names):
            out[nm][0][k] = blk[:, o].mean()
            out[nm][1][k] = blk[:, o].std(ddof=1) / math.sqrt(nblocks)
        for nm, f in (("C", lambda m: (m[iN2] - m[iN] ** 2 - m[iN]) / N), ("dMdT", lambda m: -(m[iMn] - m[iM] * m[iN]) / T)):
            tot = blk.sum(0)
            loo = np.array([f((tot - blk[b]) / (nblocks - 1)) for b in range(nblocks)])
            out[nm][0][k] = f(tot / nblocks)
            out[nm][1][k] = math.sqrt((nblocks - 1) / nblocks * np.sum((loo - loo.mean()) ** 2))
    out["T"] = Ts
    return out


# ------------------------------------------------------------------------------------------------------------------
def read_thermo(run):
    """thermo.csv of one qmc-tfim run folder as dict of arrays, plus its manifest and disorder record."""
    rows = list(csv.DictReader(open(os.path.join(run, "thermo.csv"))))
    keys = [k for k in rows[0] if k != "flags"]
    d = {k: np.array([float(r[k]) if r[k] not in ("", "null") else np.nan for r in rows]) for k in keys}
    d["flags"] = [r["flags"] for r in rows]
    d["manifest"] = json.load(open(os.path.join(run, "manifest.json")))
    d["disorder"] = json.load(open(os.path.join(run, "disorder.json")))
    d["frozen_sites"] = np.zeros(len(rows), int)          # per T: sites frozen in one state (qmc_tfim.cpp header)
    d["frozen"] = []
    pt = os.path.join(run, "pt.csv")
    if os.path.exists(pt):
        prow = list(csv.DictReader(open(pt)))
        if prow and "frozen_sites" in prow[0]:
            d["frozen_sites"] = np.array([int(r["frozen_sites"]) for r in prow])
    fz = os.path.join(run, "frozen.csv")
    if os.path.exists(fz):
        d["frozen"] = [{"slot": int(r["slot"]), "T": float(r["T"]), "site": int(r["site"]), "Delta": float(r["Delta"]),
                        "Sz": float(r["Sz"])} for r in csv.DictReader(open(fz))]
    return d


def disorder_average(runs, min_realizations=20):
    """Average qmc-tfim runs that differ only in the disorder realization (and the MC seed/stream). The quoted error
    is the realization scatter (std/sqrt(R)); the mean within-run error is reported beside it. Refuses runs from
    different builds, models parameters or temperature ladders."""
    ds = [read_thermo(r) for r in runs]
    commits = {d["manifest"]["build"]["commit"] for d in ds}
    if len(commits) > 1:
        raise ValueError(f"runs from different builds: {sorted(commits)}")
    skip = {"realization", "seed", "stream", "out", "resume", "stop_after", "threads", "allow_dirty", "ckpt_every",
            "delta_file", "config"}
    cfgs = {json.dumps({k: v for k, v in d["manifest"]["config"].items() if k not in skip}, sort_keys=True) for d in ds}
    if len(cfgs) > 1:
        raise ValueError("runs differ in more than the realization and the seed")
    Ts = ds[0]["T"]
    if any(len(d["T"]) != len(Ts) or not np.allclose(d["T"], Ts) for d in ds):
        raise ValueError("runs have different temperatures")
    reals = [d["disorder"]["realization"] for d in ds]
    if len(set(reals)) != len(reals):
        raise ValueError("a realization appears twice")
    R = len(ds)
    out = {"T": Ts, "n_realizations": R, "build": next(iter(commits)), "flags": []}
    if R < min_realizations:
        out["flags"].append(f"realizations<{min_realizations}")
    names = list(ds[0]["manifest"]["observables"]) + ["C", "dMdT"]
    for k in names:
        x = np.array([d[k] for d in ds])
        e = np.array([d["d" + k] for d in ds])
        out[k] = x.mean(0)
        out[k + "_scatter"] = x.std(0, ddof=1) / math.sqrt(R) if R > 1 else np.full(len(Ts), np.nan)
        out[k + "_within"] = np.sqrt(np.sum(e ** 2, 0)) / R
    out["run_flags"] = sorted({f for d in ds for fl in d["flags"] for f in fl.split(";") if f})
    out["frozen_sites"] = np.sum([d["frozen_sites"] for d in ds], axis=0)   # per T, summed over the realizations
    return out


# ------------------------------------------------------------------------------------------------------------------
_TRACE = {}


def _trace_block(args):
    """Lanczos from each basis state of one block (all columns at once); returns the partial thermal sums."""
    lo, hi = args
    H, m, betas, e0, diag = _TRACE["H"], _TRACE["m"], _TRACE["betas"], _TRACE["e0"], _TRACE["diag"]
    from scipy.linalg import eigh_tridiagonal
    D = H.shape[0]
    B = hi - lo
    v = np.zeros((D, B))
    v[np.arange(lo, hi), np.arange(B)] = 1.0
    vp = np.zeros_like(v)
    bp = np.zeros(B)
    a = np.zeros((m, B))
    b = np.zeros((m, B))
    for j in range(m):
        w = H @ v
        a[j] = np.einsum("ij,ij->j", v, w)
        w -= a[j] * v + bp * vp
        bj = np.linalg.norm(w, axis=0)
        b[j] = bj
        ok = bj > 1e-12 * max(1.0, abs(e0))
        w[:, ok] /= bj[ok]
        w[:, ~ok] = 0.0
        vp, v, bp = v, w, np.where(ok, bj, 0.0)
    nT = len(betas)
    z = np.zeros((nT, B))
    e1 = np.zeros((nT, B))
    e2 = np.zeros((nT, B))
    for c in range(B):
        k = m
        stop = np.nonzero(b[: m - 1, c] == 0)[0]
        if len(stop):
            k = stop[0] + 1                                  # invariant subspace reached
        th, U = eigh_tridiagonal(a[:k, c], b[: k - 1, c])
        wt = U[0] ** 2
        x = np.exp(-np.outer(betas, th - e0)) * wt          # (nT, k)
        z[:, c] = x.sum(1)
        e1[:, c] = x @ th
        e2[:, c] = x @ th ** 2
    d = diag[lo:hi]                                          # (B, n_diag)
    return z.sum(1), e1.sum(1), e2.sum(1), z @ d, e1 @ d


def exact_trace_thermo(model, Ts, measure=None, krylov=200, block=256, workers=1):
    """Exact thermodynamics of a zz/hz/hx model by the complete basis trace: Tr f(H) = sum over all 2^N basis states
    |a> of <a|f(H)|a>, each from an m-step Lanczos (Gauss) quadrature started at |a> (no sampling; exact once the
    quadrature has converged in m, which the caller checks by comparing two m). Gives E, C (per site), M, dMdT,
    E<class>, Sz<group> (all diagonal operators) in the engine's conventions; not S^x. For N up to ~18."""
    import multiprocessing as mp

    import scipy.sparse as sp
    import scipy.sparse.linalg as sla

    tab = IsingTables(model, [], measure if measure is not None else IsingMeasure())
    ms = tab.measure
    n = model.n
    zz, hz, lam = _model_arrays(model)
    states = np.arange(1 << n, dtype=np.uint64)
    dg, r, c, v, _ = model.matrix_elements(states)
    H = (sp.csr_matrix((v, (r, c)), shape=(1 << n, 1 << n)) + sp.diags(dg)).tocsr()
    e0 = float(sla.eigsh(H, k=1, which="SA", tol=1e-12)[0][0]) if n > 6 else float(np.linalg.eigvalsh(H.toarray())[0])
    bits = ((states.astype(np.int64)[:, None] >> np.arange(n)) & 1).astype(float)
    s = bits - 0.5
    cols = [s @ np.asarray(ms.mw) / ms.mnorm]
    names = ["M"]
    zzc = list(ms.zzclass) if len(ms.zzclass) else [0] * len(zz)
    for k, cn in enumerate(ms.class_names):
        e = np.zeros(1 << n)
        for (i, j, J), cc in zip(zz, zzc):
            if cc == k:
                e += J * s[:, i] * s[:, j]
        cols.append(e / ms.cnorm)
        names.append("E" + cn)
    grp = np.asarray(ms.group)
    for g, gn in enumerate(ms.group_names):
        cols.append(s[:, grp == g].sum(1) / max(1, (grp == g).sum()))
        names.append("Sz" + gn)
    diag = np.stack(cols, 1)
    Ts = np.asarray(Ts, float)
    betas = 1 / Ts
    _TRACE.update(H=H, m=int(min(krylov, 1 << n)), betas=betas, e0=e0, diag=diag)
    jobs = [(lo, min(lo + block, 1 << n)) for lo in range(0, 1 << n, block)]
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as p:
            parts = p.map(_trace_block, jobs)
    else:
        parts = [_trace_block(j) for j in jobs]
    Z = sum(p[0] for p in parts)
    E1 = sum(p[1] for p in parts) / Z
    E2 = sum(p[2] for p in parts) / Z
    O = sum(p[3] for p in parts) / Z[:, None]
    OH = sum(p[4] for p in parts) / Z[:, None]
    out = {"T": Ts, "E": E1 / n, "C": (E2 - E1 ** 2) / Ts ** 2 / n, "e0": e0, "krylov": _TRACE["m"]}
    for k, nm in enumerate(names):
        out[nm] = O[:, k]
    out["dMdT"] = (OH[:, 0] - O[:, 0] * E1) / Ts ** 2
    return out
