"""Exact references for GFMC on small systems (tier 0, tier 1): the Hamiltonian of a GFMC Problem in a basis of
S^z states (gauged basis, the same move tables as the engine, so bulk-model environment terms and RK are included),
ice-state enumeration, the explicitly built lattice fixed-node Hamiltonian H_FN^gamma of a guide (ten Haaf et al.
1995), and the exact importance-sampled propagator that a
single GFMC interval must reproduce."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .guides import roles

E_DIR = np.array([[-1, -1, -1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]], np.int64)     # polarization axes (conventions)


def spins(states, n):
    """uint64 states -> (D, n) int8 spins +-1 (bit i = site i up)."""
    s = np.asarray(states, np.uint64)
    return (2 * ((s[:, None] >> np.arange(n, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(np.int8) - 1)


def bits(X):
    X = np.asarray(X)
    return ((X > 0).astype(np.uint64) << np.arange(X.shape[1], dtype=np.uint64)).sum(1, dtype=np.uint64)


def sz_basis(n, n_up):
    from ..ed import basis
    return basis(n, n_up)


def ice_states(cl, sector=None):
    """All 2-in-2-out states of a pyrochlore cluster (n <= 64) as sorted uint64; sector = polarization P (suite
    convention P = sum_i s_i e_sub(i)) keeps one sector."""
    n = cl.n
    if n > 64:
        raise ValueError("ice_states: n <= 64")
    tets = [list(t) for t in cl.tets]
    st = [list(x) for x in cl.site_tets]
    order, seen, queue = [], set(), [0]
    while queue:                                      # BFS over sites through shared tetrahedra
        s = queue.pop(0)
        if s in seen:
            continue
        seen.add(s)
        order.append(s)
        for t in st[s]:
            for u in tets[t]:
                if u not in seen:
                    queue.append(u)
    states = np.zeros(1, np.uint64)
    assigned = np.zeros(n, bool)
    for s in order:
        b = np.uint64(1) << np.uint64(s)
        states = np.concatenate([states, states | b])
        assigned[s] = True
        for t in st[s]:
            sites = tets[t]
            a = [u for u in sites if assigned[u]]
            up = sum(((states >> np.uint64(u)) & np.uint64(1)).astype(np.int64) for u in a)
            ok = (up <= 2) & (len(a) - up <= 2)
            states = states[ok]
    states = np.sort(states)
    if sector is not None:
        X = spins(states, n)
        P = X.astype(np.int64) @ E_DIR[np.asarray(cl.sub)]
        states = states[np.all(P == np.asarray(sector, np.int64), axis=1)]
    return states


def polarization(cl, X):
    return np.asarray(X, np.int64) @ E_DIR[np.asarray(cl.sub)]


def problem_matrix(problem, states):
    """H of a GFMC Problem on the sorted uint64 basis `states` (n <= 64) in the gauged basis: diagonal V(x),
    off-diagonal -amp_k(x) for every valid move k (environment terms included). Moves leaving the basis raise."""
    n = problem.n
    states = np.asarray(states, np.uint64)
    D = len(states)
    X = spins(states, n)
    diag = np.concatenate([problem.diag_np(X[i:i + 8192]) for i in range(0, D, 8192)]) if D else np.zeros(0)
    rows, cols, vals = [np.arange(D)], [np.arange(D)], [diag]
    env_phi = None
    if problem.env is not None:
        envF, _ = problem.env
        env_phi = np.concatenate([envF.values(X[i:i + 4096]).astype(np.float32) for i in range(0, D, 4096)])
    for k in range(problem.K):
        s = problem.msites[k][problem.mpat[k] != 0]
        p = problem.mpat[k][problem.mpat[k] != 0]
        m = np.uint64(0)
        pb = np.uint64(0)
        for site, pat in zip(s, p):
            m |= np.uint64(1) << np.uint64(site)
            if pat > 0:
                pb |= np.uint64(1) << np.uint64(site)
        sm = states & m
        r = np.flatnonzero((sm == pb) | (sm == (m ^ pb)))
        if not len(r):
            continue
        new = states[r] ^ m
        c = np.searchsorted(states, new)
        c = np.clip(c, 0, D - 1)
        if not np.all(states[c] == new):
            raise RuntimeError(f"move {k} leaves the basis")
        amp = np.full(len(r), problem.amp[k])
        if env_phi is not None:
            for f, cb, ca in problem.env[1][k]:
                amp = amp + cb * env_phi[r, f] + ca * env_phi[c, f]
        rows.append(r); cols.append(c); vals.append(-amp)
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(D, D))
    H.sum_duplicates()
    return H


def guide_vector(guide, cl, states, which="node"):
    """Real guide values on the basis (sign from the node guide; amplitude from `which` role), normalized to max 1."""
    imp, node = roles(guide)
    X = spins(states, cl.n)
    ln = np.concatenate([np.asarray(_lp(node, cl, X[i:i + 4096])) for i in range(0, len(X), 4096)])
    if which == "node":
        la = ln.real
    else:
        la = np.concatenate([np.asarray(_lp(imp, cl, X[i:i + 4096])) for i in range(0, len(X), 4096)]).real
    sgn = np.where(np.isfinite(la), np.sign(np.cos(ln.imag)), 0.0)
    top = np.max(la[np.isfinite(la)])
    return sgn * np.exp(np.where(np.isfinite(la), la - top, -np.inf))


def _lp(g, cl, X):
    if hasattr(g, "bind"):
        g.bind(cl)
    return np.asarray(g.log_psi(X))


def fixed_node_matrix(H, psi, gamma=0.0):
    """H^gamma = H + (1 + gamma)(H_FN - H) for the guide values psi (real, with signs) on the basis: a pair (x, y) is
    sign-violating if H_xy psi_x psi_y > 0; H_FN drops it and adds H_xy psi_y/psi_x to the diagonal of x. States with
    psi = 0 are removed (the walk never reaches them). gamma = 0: the standard fixed node, E_FN >= E0; E(gamma) is
    concave and non-decreasing with E(-1) = E0. Returns (H^gamma on the support, support index, violating fraction)."""
    keep = np.flatnonzero(psi != 0)
    Hs = H[keep][:, keep].tocoo()
    p = psi[keep]
    off = Hs.row != Hs.col
    viol = off & (Hs.data * p[Hs.row] * p[Hs.col] > 0)
    add = np.bincount(Hs.row[viol], weights=Hs.data[viol] * p[Hs.col[viol]] / p[Hs.row[viol]], minlength=len(keep))
    W = sp.coo_matrix((-Hs.data[viol], (Hs.row[viol], Hs.col[viol])), shape=Hs.shape) + sp.diags(add)
    frac = float(viol.sum()) / max(1, int(off.sum()))
    return (Hs + (1.0 + gamma) * W).tocsr(), keep, frac


def lowest(H, v0=None):
    if H.shape[0] <= 400:
        w, v = np.linalg.eigh(H.toarray())
        return float(w[0]), v[:, 0]
    w, v = spla.eigsh(H, k=1, which="SA", tol=1e-12, ncv=min(64, H.shape[0] - 1), maxiter=200000, v0=v0)
    return float(w[0]), v[:, 0]


def importance_propagator(H, psi_imp, psi_node, gamma, tau, ET=0.0):
    """Exact one-interval GFMC propagator on a small basis: Gt[y, x] = |psi_I(y)| <y|exp(-tau (H^gamma_FN - ET))|x>
    s(y) s(x) / |psi_I(x)|, the expected weight of a walker started at x that sits at y after tau (s = node sign).
    H^gamma_FN uses the node guide psi_node (sign and violating-move diagonal), the importance amplitude psi_imp."""
    from scipy.linalg import expm
    Hg, keep, _ = fixed_node_matrix(H, psi_node, gamma)
    A = np.abs(psi_imp[keep])
    s = np.sign(psi_node[keep])
    U = expm(-tau * (Hg.toarray() - ET * np.eye(len(keep))))
    return (A[:, None] * s[:, None]) * U * (s[None, :] / A[None, :]), keep
