"""Error analysis: binning with plateau and tau_int, Sokal window, jackknife, seed combination; tests of
per-seed means against references that account for correlated observables (Hotelling T^2, one and two samples)."""
import csv
import json
import os

import numpy as np


def binning(x, min_bins: int = 32) -> dict:
    """Errors at bin lengths 2^k; the quoted error is the one at the longest length with >= min_bins bins."""
    x = np.asarray(x, float)
    errs, k = [], 0
    while len(x) >= min_bins:
        errs.append(x.std(ddof=1) / np.sqrt(len(x)))
        x = 0.5 * (x[: len(x) // 2 * 2:2] + x[1: len(x) // 2 * 2:2])
        k += 1
    if not errs:
        return {"error": np.nan, "tau_int": np.nan, "plateau": False, "errors": []}
    e = errs[-1]
    plateau = len(errs) >= 3 and abs(errs[-1] - errs[-2]) <= 0.1 * errs[-1]
    tau = 0.5 * (e / errs[0]) ** 2 if errs[0] > 0 else np.nan
    return {"error": e, "tau_int": tau, "plateau": plateau, "errors": errs}


def sokal_tau(x, c: float = 6.0) -> float:
    """Integrated autocorrelation time with Sokal's automatic window W >= c tau (Sokal 1997)."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n] / np.arange(n, 0, -1)
    rho = acf / acf[0]
    tau = 0.5
    for w in range(1, n):
        tau += rho[w]
        if w >= c * tau:
            break
    return float(tau)


def jackknife(fn, samples):
    """Delete-one jackknife of fn over the leading axis of samples (e.g. one row per seed): (value, error)."""
    s = np.asarray(samples, float)
    n = len(s)
    full = fn(s)
    loo = np.array([fn(np.delete(s, i, axis=0)) for i in range(n)])
    return full, np.sqrt((n - 1) / n * np.sum((loo - loo.mean(0)) ** 2, axis=0))


def block_jackknife(bins, f, max_blocks: int = 32):
    """Delete-a-block jackknife over measurement bins using every bin, as the programs' C, chiu, dMdT and every
    qmc-worm column (C++ qmc/jackknife.hpp): the nb bins (rows of per-bin means) form B = min(nb, max_blocks)
    consecutive blocks whose sizes differ by at most one (the first nb % B get one bin more); value = f(mean over all
    bins); error from the delete-a-group jackknife for unequal groups (Busing, Meijer and van der Leeden 1999).
    Use it to recompute a derived column from bins.jsonl. Returns (value, error)."""
    x = np.asarray(bins, float)
    nb = len(x)
    if nb == 0:
        return np.nan, np.nan
    if nb < 2:
        return f(x[0]), np.nan
    B = min(nb, max(2, max_blocks))
    m = np.array([nb // B + (j < nb % B) for j in range(B)])
    edges = np.concatenate([[0], np.cumsum(m)])
    tot = x.sum(0)
    full = f(tot / nb)
    fj = np.array([f((tot - x[edges[j]:edges[j + 1]].sum(0)) / (nb - m[j])) for j in range(B)])
    h = nb / m
    pseudo = h * full - (h - 1) * fj
    pbar = B * full - np.sum((1 - m / nb) * fj)
    return full, float(np.sqrt(np.sum((pseudo - pbar) ** 2 / (h - 1)) / B))


def combine_seeds(means, errors=None, min_seeds: int = 8) -> dict:
    """Quoted error = scatter of per-seed means; the within-run error is reported beside it (flag if > 2x apart)."""
    m = np.asarray(means, float)
    n = len(m)
    scatter = m.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    within = np.sqrt(np.sum(np.asarray(errors, float) ** 2)) / n if errors is not None else np.nan
    flags = []
    if n < min_seeds:
        flags.append(f"n_seeds<{min_seeds}")
    if np.isfinite(within) and np.isfinite(scatter) and within > 0 and not 0.5 <= scatter / within <= 2:
        flags.append("seed-vs-bins>2x")
    return {"mean": float(m.mean()), "error": float(scatter), "error_source": "seeds", "within_run_error": float(within),
            "n_seeds": n, "flags": flags}


def read_run(path: str) -> dict:
    """manifest, bins (dict name -> array) and summary rows of one run folder."""
    man = json.load(open(os.path.join(path, "manifest.json")))
    rows = [json.loads(line) for line in open(os.path.join(path, "bins.jsonl")) if line.strip()]
    names = [k for k in rows[0] if k != "bin"] if rows else []
    bins = {k: np.array([r[k] for r in rows], float) for k in names}
    summ = list(csv.DictReader(open(os.path.join(path, "summary.csv")))) if os.path.exists(os.path.join(path, "summary.csv")) else []
    return {"manifest": man, "bins": bins, "summary": summ}


def report_line(name, mean, err, source, n, tau=np.nan, flags=(), runs=()) -> str:
    return (f"{name}: {mean:.10g} +- {err:.3g} ({source}, n={n}, tau_int={tau:.3g}) flags=[{','.join(flags)}] "
            f"runs=[{','.join(runs)}]")


# ------------------------------------------------------------------------------- comparing seeds with references
# Several observables measured in the same runs (E, G_same, G_cross, ...) are correlated (|r| up to 0.99 in the
# spin-ice regime), so their z values are not independent and a chi^2 over them is miscalibrated (a correct 48-value
# set false-failed ~5% of the time at a nominal 1%). These tests use the seeds' covariance.
def t_to_normal(z, dof):
    """Normal-equivalent z of a Student-t distributed z with dof degrees of freedom (same two-sided p)."""
    from scipy.stats import norm, t as student_t
    z, dof = np.asarray(z, float), np.broadcast_to(np.asarray(dof, float), np.shape(z))
    return np.sign(z) * norm.isf(student_t.sf(np.abs(z), dof))


def hotelling_vs_ref(X, ref) -> dict:
    """One-sample Hotelling T^2 of per-seed means X (n seeds x k observables) against exact values ref (k): T^2 =
    n d^T S^-1 d with d = mean - ref and S the seeds' covariance; (n - k)/(k (n - 1)) T^2 ~ F(k, n - k).
    Also each observable's z = d / (s / sqrt n) and its normal equivalent through t(n - 1).
    Returns {tsq (= T^2), p, k, n, z, z_normal}."""
    from scipy.stats import f as fdist
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    n, k = X.shape
    if n <= k:
        raise ValueError(f"Hotelling needs more seeds ({n}) than observables ({k})")
    d = X.mean(0) - np.asarray(ref, float)
    S = np.cov(X.T).reshape(k, k)
    t2 = float(n * d @ np.linalg.solve(S, d))
    p = float(fdist.sf((n - k) / (k * (n - 1)) * t2, k, n - k))
    z = d / np.sqrt(np.diag(S) / n)
    return {"tsq": t2, "p": p, "k": k, "n": n, "z": z, "z_normal": t_to_normal(z, n - 1)}


def hotelling_two_sample(X1, X2) -> dict:
    """Two-sample Hotelling T^2 with unequal covariances (multivariate Behrens-Fisher; Krishnamoorthy & Yu, Stat. Prob.
    Lett. 66, 161 (2004), with the n_i - 1 weights that reduce to Welch-Satterthwaite for one observable):
    T^2 = d^T St^-1 d, St = S1/n1 + S2/n2, nu = (k + k^2) / sum_i [tr((V_i St^-1)^2) + tr(V_i St^-1)^2] / (n_i - 1),
    V_i = S_i/n_i; (nu - k + 1)/(nu k) T^2 ~ F(k, nu - k + 1). Also each observable's Welch z, its Welch dof and normal
    equivalent. Returns {tsq (= T^2), p, k, nu, z, dof, z_normal}."""
    from scipy.stats import f as fdist
    X1, X2 = (np.asarray(x, float) for x in (X1, X2))
    X1, X2 = (x[:, None] if x.ndim == 1 else x for x in (X1, X2))
    (n1, k), (n2, k2) = X1.shape, X2.shape
    if k != k2 or min(n1, n2) <= k:
        raise ValueError("two-sample Hotelling needs the same observables and more seeds than observables per side")
    V1, V2 = np.cov(X1.T).reshape(k, k) / n1, np.cov(X2.T).reshape(k, k) / n2
    St = V1 + V2
    d = X1.mean(0) - X2.mean(0)
    Si = np.linalg.inv(St)
    t2 = float(d @ Si @ d)
    den = sum((np.trace(V @ Si @ V @ Si) + np.trace(V @ Si) ** 2) / (n - 1) for V, n in ((V1, n1), (V2, n2)))
    nu = (k + k * k) / den
    p = float(fdist.sf((nu - k + 1) / (nu * k) * t2, k, nu - k + 1))
    s1, s2 = np.sqrt(np.diag(V1)), np.sqrt(np.diag(V2))
    z = d / np.hypot(s1, s2)
    dof = (s1 ** 2 + s2 ** 2) ** 2 / (s1 ** 4 / (n1 - 1) + s2 ** 4 / (n2 - 1))
    return {"tsq": t2, "p": p, "k": k, "nu": float(nu), "z": z, "dof": dof, "z_normal": t_to_normal(z, dof)}


def combine_p(ps, ks) -> float:
    """p of a set of independent tests (points), each with p_i over k_i observables: sum of the chi^2(k_i) quantiles
    of the p_i against chi^2(sum k_i). For single observables this is the chi^2 of the normal-equivalent z values."""
    from scipy.stats import chi2
    ps, ks = np.asarray(ps, float), np.broadcast_to(np.asarray(ks, float), np.shape(ps))
    q = chi2.isf(np.clip(ps, 1e-300, 1.0), ks)
    return float(chi2.sf(q.sum(), ks.sum()))
