"""Exact references for the directed-loop SSE and the worm (used by the tests and the examples).

- `thermo(model, Ts, ...)`: dense ED (n <= ~12 sites) of the suite's own Model object: E, C, uniform and staggered
  susceptibilities, <S^z_i S^z_j>, the transverse Green's functions G_ij = int_0^beta dtau <S+_i(tau) S-_j + S-_i(tau)
  S+_j> (Lehmann sums) and the stiffness rho_s = (1/(d N)) sum_a d^2F/dA_a^2 under a uniform twist A (analytic:
  diamagnetic minus current-current term). All in the conventions of SseXxz (qmc/sse_xxz.hpp).
- `bethe_xxz_e0(L, Delta, M=None)`: ground-state energy of the periodic XXZ chain H = sum S^x S^x + S^y S^y + Delta
  S^z S^z (J = 1, L even, -1 < Delta <= 1) from the Bethe equations with L/2 real rapidities (M < L/2: the lowest
  state at S^z = L/2 - M, for the finite-size gap).
- `xx_chain(L, Ts, J)`: E(T), C(T) of the periodic XX chain J sum (S^x S^x + S^y S^y) by Jordan-Wigner, with the
  boundary condition set by the fermion parity (antiperiodic for even, periodic for odd fermion number).
"""
import numpy as np
from scipy.optimize import fsolve

from . import ed


def _kernel(E, beta):
    """K_mn = int_0^beta e^{-(beta - tau) E_m} e^{-tau E_n} dtau (energies shifted so min(E) = 0)."""
    w = np.exp(-beta * E)
    dE = E[:, None] - E[None, :]
    deg = np.abs(dE) < 1e-10
    with np.errstate(divide="ignore", invalid="ignore"):
        K = np.where(deg, beta * 0.5 * (w[:, None] + w[None, :]), (w[None, :] - w[:, None]) / np.where(deg, 1.0, dE))
    return K


def _splus(n, i):
    """S+_i as a dense 2^n matrix (bit i = 1 is up)."""
    d = 1 << n
    x = np.arange(d)
    m = np.zeros((d, d))
    lo = x[(x >> i & 1) == 0]
    m[lo | (1 << i), lo] = 1.0
    return m


def thermo(model, Ts, stagger=None, hop_disp=None, dim=0, groups=None, pairs=None):
    """Dense-ED thermodynamics of `model` (physical matrix elements; the gauge does not enter).
    stagger: per-site weights of M_s; hop_disp: per hop object (model order) displacement r_j - r_i, for rho_s;
    groups: per-site group for the (1/N) group-pair sums of G and Czz; pairs: list of (i, j) for G_ij and Czz_ij.
    Returns dict of arrays over Ts: E, C, M, chiu, (chis, Ss), (rhos), G[a][b], Czz[a][b], Gij, Czzij, chix."""
    n = model.n
    H = ed.sparse_h(model, ed.basis(n)).toarray()
    E, V = np.linalg.eigh(H)
    E0 = E[0]
    Es = E - E0
    d = 1 << n
    x = np.arange(d)
    sz = np.array([((x >> i) & 1) - 0.5 for i in range(n)])          # (n, d)
    Mz = sz.sum(0)
    V2 = V ** 2
    Sp = [V.T @ _splus(n, i) @ V for i in range(n)]
    groups = np.zeros(n, int) if groups is None else np.asarray(groups)
    ng = groups.max() + 1
    out = {k: [] for k in ["E", "C", "M", "chiu", "chix", "G", "Czz", "Gij", "Czzij", "chis", "Ss", "rhos"]}
    if stagger is not None:
        Ms = np.asarray(stagger) @ sz
        A = V.T @ (Ms[:, None] * V)
    if hop_disp is not None:
        hops = [(s, a) for kind, sites, amps in model.terms if kind == "hop" for s, a in zip(sites, amps)]
        hop_disp = np.asarray(hop_disp, float).reshape(len(hops), 3)
        Kd = np.zeros((d, d))
        Jc = [np.zeros((d, d)) for _ in range(3)]
        for ((i, j), t), dv in zip(hops, hop_disp):
            P = _splus(n, j) @ _splus(n, i).T                # S+_j S-_i: up spin moves i -> j
            Kd += t * (dv @ dv) * (P + P.T)
            for a in range(3):
                Jc[a] += t * dv[a] * (P - P.T)                # J_a = -i (this); |J_mn|^2 = (V^T X V)_mn^2
        Kd = V.T @ Kd @ V
        Jc = [V.T @ X @ V for X in Jc]
    for T in Ts:
        b = 1.0 / T
        w = np.exp(-b * Es)
        Z = w.sum()
        e = (w * E).sum() / Z
        out["E"].append(e / n)
        out["C"].append(b * b * ((w * E * E).sum() / Z - e * e) / n)
        p = V2 @ w / Z                                        # basis-state probabilities
        m1, m2 = p @ Mz, p @ (Mz * Mz)
        out["M"].append(m1 / n)
        out["chiu"].append(b * (m2 - m1 * m1) / n)
        K = _kernel(Es, b)
        G = np.array([[2 * np.sum(Sp[i] * Sp[j] * K) / Z for j in range(n)] for i in range(n)])
        Czz = np.einsum("x,ix,jx->ij", p, sz, sz)
        out["Gij"].append(G)
        out["Czzij"].append(Czz)
        out["chix"].append(G.sum() / (4 * n))
        out["G"].append(np.array([[G[np.ix_(groups == a, groups == c)].sum() / n for c in range(ng)] for a in range(ng)]))
        out["Czz"].append(np.array([[Czz[np.ix_(groups == a, groups == c)].sum() / n for c in range(ng)] for a in range(ng)]))
        if stagger is not None:
            out["chis"].append(np.sum(A * A * K) / Z / n)
            out["Ss"].append(p @ (Ms * Ms) / n)
        if hop_disp is not None:
            dia = np.sum(np.diag(Kd) * w) / Z
            par = sum(np.sum(J * J * K) for J in Jc) / Z
            out["rhos"].append((dia - par) / (dim * n))
    return {k: np.array(v) for k, v in out.items() if len(v)}


def transverse_x(model, Ts):
    """Dense ED: <X>/N with X = sum_i (S+_i + S-_i) (the transverse-field probe of the worm), physical basis."""
    n = model.n
    H = ed.sparse_h(model, ed.basis(n)).toarray()
    E, V = np.linalg.eigh(H)
    d = 1 << n
    x = np.arange(d)
    X = np.zeros((d, d))
    for i in range(n):
        X[x ^ (1 << i), x] += 1.0
    Xd = np.einsum("ij,ik,kj->j", V, X, V)
    out = []
    for T in Ts:
        w = np.exp(-(E - E[0]) / T)
        out.append((w * Xd).sum() / w.sum() / n)
    return np.array(out)


# ------------------------------------------------------------------------------------------------- Bethe ansatz
def bethe_xxz_e0(L, Delta, tol=1e-13, M=None):
    """Ground-state energy of the periodic spin-1/2 XXZ chain H = sum_j (S^x S^x + S^y S^y + Delta S^z S^z) (J = 1)
    for even L and -1 < Delta <= 1: M = L/2 real rapidities with quantum numbers I_j = -(M-1)/2 ... (M-1)/2 in
    L theta1(l_j) = 2 pi I_j + sum_k theta2(l_j - l_k), E = L Delta / 4 - sum_j eps(l_j).
    M < L/2 gives the lowest state with M flipped spins, S^z = L/2 - M (the same symmetric quantum numbers), e.g. the
    S^z = 1 doublet that sets the finite-size gap E(L/2 - 1) - E(L/2)."""
    if L % 2:
        raise ValueError("even L only")
    M = L // 2 if M is None else int(M)
    if not 0 < M <= L // 2:
        raise ValueError("0 < M <= L/2")
    Ij = np.arange(M) - (M - 1) / 2.0
    if abs(Delta - 1.0) < 1e-14:                                   # XXX
        th1 = lambda x: 2 * np.arctan(2 * x)
        th2 = lambda x: 2 * np.arctan(x)
        eps = lambda x: 2.0 / (4 * x * x + 1)
        inv1 = lambda y: np.tan(y / 2) / 2
    else:
        if not (-1 < Delta < 1):
            raise ValueError("-1 < Delta <= 1")
        g = np.arccos(Delta)
        th1 = lambda x: 2 * np.arctan(np.tanh(x) / np.tan(g / 2))
        th2 = lambda x: 2 * np.arctan(np.tanh(x) / np.tan(g))
        eps = lambda x: np.sin(g) ** 2 / (np.cosh(2 * x) - np.cos(g))
        inv1 = lambda y: np.arctanh(np.clip(np.tan(y / 2) * np.tan(g / 2), -1 + 1e-15, 1 - 1e-15))
    lam = inv1(2 * np.pi * Ij / L)

    def f(l):
        return L * th1(l) - 2 * np.pi * Ij - th2(l[:, None] - l[None, :]).sum(1)

    for _ in range(200):                                           # damped fixed point, then polish
        new = inv1((2 * np.pi * Ij + th2(lam[:, None] - lam[None, :]).sum(1)) / L)
        if np.max(np.abs(new - lam)) < 1e-12:
            lam = new
            break
        lam = 0.5 * (lam + new)
    lam = fsolve(f, lam, xtol=tol)
    if np.max(np.abs(f(lam))) > 1e-9:
        raise RuntimeError("Bethe equations did not converge")
    return L * Delta / 4.0 - eps(lam).sum()


# ------------------------------------------------------------------------------------------------- XX chain
def xx_chain(L, Ts, J=1.0):
    """E(T)/L and C(T)/L of H = J sum_{j=1}^{L} (S^x_j S^x_{j+1} + S^y_j S^y_{j+1}), periodic, by Jordan-Wigner:
    eps_k = J cos k, Z = (Z_A^+ + Z_A^- + Z_P^+ - Z_P^-)/2 with Z^{+-} = prod_k (1 +- e^{-beta eps_k}),
    A: k = (2m+1) pi / L (even fermion number), P: k = 2 m pi / L (odd)."""
    kA = (2 * np.arange(L) + 1) * np.pi / L
    kP = 2 * np.arange(L) * np.pi / L
    E_out, C_out = [], []
    for T in Ts:
        b = 1.0 / T
        terms = []                                                  # (coef, log|Z_s|, sign, D1, D2)
        for k, coefs in ((kA, (0.5, 0.5)), (kP, (0.5, -0.5))):
            e = J * np.cos(k)
            for sig, c in zip((1.0, -1.0), coefs):
                if sig < 0 and np.any(np.abs(e) < 1e-12):
                    continue                                        # an exact zero mode: Z_s = 0 identically
                f = 1 + sig * np.exp(-b * e)                        # may be negative for sig = -1
                lz = np.sum(np.log(np.abs(f)))
                sgn = np.prod(np.sign(f))
                D1 = np.sum(-sig * e / (np.exp(b * e) + sig))
                D2 = np.sum(sig * e * e * np.exp(b * e) / (np.exp(b * e) + sig) ** 2)
                terms.append((c * sgn, lz, D1, D2))
        lmax = max(t[1] for t in terms)
        Z = sum(c * np.exp(lz - lmax) for c, lz, _, _ in terms)
        Z1 = sum(c * np.exp(lz - lmax) * D1 for c, lz, D1, _ in terms)
        Z2 = sum(c * np.exp(lz - lmax) * (D2 + D1 * D1) for c, lz, D1, D2 in terms)
        E = -Z1 / Z
        E_out.append(E / L)
        C_out.append(b * b * (Z2 / Z - (Z1 / Z) ** 2) / L)
    return np.array(E_out), np.array(C_out)
