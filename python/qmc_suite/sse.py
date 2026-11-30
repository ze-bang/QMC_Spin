"""In-process driver for the directed-loop SSE (SseXxz), used by the tests and for quick checks.
Production runs use the qmc-sse program (run folders, checkpoints); this helper keeps everything in memory.

simulate(model, Ts, sweeps, therm, ...) runs one independent chain per temperature (stream (stream << 20) + k, as
qmc-sse) and returns {name: (mean[T], error[T])} for every observable of XxzTables.obs_names(), plus the derived
C = (<n^2> - <n>^2 - <n>)/N, chiu = beta (<M2> - N <M>^2) (both by a delete-one-bin jackknife) and, with corr=True,
the class-resolved "Gcls" and "Czzcls" arrays. Errors: standard error of `nbins` equal bins (bins are taken much
longer than the autocorrelation time in the tests; the run-folder tools do the plateau analysis)."""
import numpy as np

from . import Rng, SseXxz, XxzMeasure, XxzTables


def jackknife(bins, f):
    """bins: (B, k) bin means; f(mean vector) -> scalar. Returns (value, error)."""
    B = len(bins)
    tot = bins.sum(0)
    full = f(tot / B)
    js = np.array([f((tot - bins[b]) / (B - 1)) for b in range(B)])
    return full, np.sqrt((B - 1) / B * np.sum((js - js.mean()) ** 2))


def simulate(model, Ts, sweeps, therm, seed=1, stream=0, measure=None, eps=-1.0, nbins=50, corr=False, tables=None):
    tab = tables if tables is not None else XxzTables(model, measure if measure is not None else XxzMeasure(), eps)
    names = tab.obs_names()
    N = tab.N
    ix = {k: i for i, k in enumerate(names)}
    res = {k: ([], []) for k in names + ["C", "chiu"]}
    extra = {"Gcls": [], "Czzcls": [], "dGcls": [], "dCzzcls": [], "bounce": [], "nloops": [], "aborts": []}
    for k, T in enumerate(Ts):
        r = Rng(seed, (stream << 20) + k)
        s = SseXxz(tab, 1.0 / T)
        s.randomize(r)
        s.run(r, therm, False, False)
        s.adapt = False
        s.reset_stats()
        x, g, c = s.run(r, sweeps, True, corr)
        x = x.reshape(sweeps, -1)
        per = sweeps // nbins
        B = x[: per * nbins].reshape(nbins, per, -1).mean(1)
        for name, i in ix.items():
            res[name][0].append(B[:, i].mean())
            res[name][1].append(B[:, i].std(ddof=1) / np.sqrt(nbins))
        b = 1.0 / T
        C = jackknife(B, lambda m: (m[ix["n2"]] - m[ix["n"]] ** 2 - m[ix["n"]]) / N)
        chi = jackknife(B, lambda m: b * (m[ix["M2"]] - N * m[ix["M"]] ** 2))
        for name, v in (("C", C), ("chiu", chi)):
            res[name][0].append(v[0])
            res[name][1].append(v[1])
        if corr:
            for key, arr in (("Gcls", g), ("Czzcls", c)):
                a = arr.reshape(sweeps, -1)[: per * nbins].reshape(nbins, per, -1).mean(1)
                extra[key].append(a.mean(0))
                extra["d" + key].append(a.std(0, ddof=1) / np.sqrt(nbins))
        st = s.stats()
        extra["bounce"].append(st[3] / max(st[2], 1))
        extra["nloops"].append(s.nloops)
        extra["aborts"].append(st[4])
        if s.check():
            raise RuntimeError("SseXxz self-test failed: " + s.check())
    out = {k: (np.array(v[0]), np.array(v[1])) for k, v in res.items()}
    for k, v in extra.items():
        if len(v):
            out[k] = np.array(v)
    out["tables"] = tab
    return out


def pt_swap_acceptance(T, n, n_var=None):
    """Expected swap acceptance of SSE replica exchange (qmc-sse pt=1) for every neighbouring pair (k, k+1) of the
    ladder T, from the replicas' mean operator number n (thermo.csv column n) and its variance (n2 - n^2; default n,
    the Poisson width of the constant shift's operators). The swap ratio is (beta_b/beta_a)^(n_a - n_b); with n
    Gaussian, X = (n_a - n_b) ln(beta_b/beta_a) ~ N(mu, s^2) and the acceptance is E[min(1, e^X)] = Phi(mu/s) +
    e^(mu + s^2/2) Phi(-s - mu/s). For Poisson n this is ~ erfc(delta sqrt(<n>) / 2), delta = |ln(T_b/T_a)|: the
    spacing must shrink as 1/sqrt(<n>), and <n> ~ beta (sum of the diagonal shifts, eps included) grows with N and
    beta (docs/sse_xxz.md, "Replica exchange")."""
    from scipy.special import log_ndtr, ndtr
    T, n = np.asarray(T, float), np.asarray(n, float)
    v = n if n_var is None else np.asarray(n_var, float)
    lr = np.log(T[:-1] / T[1:])                  # ln(beta_b / beta_a), a = slot k, b = slot k + 1
    mu = (n[:-1] - n[1:]) * lr
    s = np.sqrt(v[:-1] + v[1:]) * np.abs(lr)
    return ndtr(mu / s) + np.exp(mu + s * s / 2 + log_ndtr(-s - mu / s))


def pt_ladder(T_anchor, n_beta, target=0.25):
    """Temperatures for SSE replica exchange: the anchors (ascending, kept exactly) with each interval split into the
    fewest equal steps in ln T whose predicted acceptance (pt_swap_acceptance with Poisson n and <n>(T) = n_beta / T)
    is >= target at every pair. n_beta = <n> T from a short run's thermo.csv (<n> T is constant to 0.1% over
    T = 0.0068-0.024 for the 16-site pyrochlore at J+- = 0.04, eps=auto)."""
    Ta = np.asarray(T_anchor, float)
    if Ta.ndim != 1 or len(Ta) < 2 or np.any(np.diff(Ta) <= 0):
        raise ValueError("pt_ladder: T_anchor must be ascending, at least two temperatures")
    out = [Ta[0]]
    for a, b in zip(Ta[:-1], Ta[1:]):
        m = 1
        while True:
            sub = np.geomspace(a, b, m + 1)
            sub[0], sub[-1] = a, b
            if np.min(pt_swap_acceptance(sub, n_beta / sub)) >= target or m >= 10000:
                break
            m += 1
        out.extend(sub[1:])
    return np.array(out)
