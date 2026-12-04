"""In-process driver for the continuous-time worm (Worm), used by the tests and for quick checks. Production runs use the
qmc-worm program (run folders, checkpoints, anneal and replica exchange); this helper keeps everything in memory.

simulate(model, spec, Ts, sweeps, therm, steps, ...) runs one independent chain per temperature (stream (stream << 20)
+ k, as qmc-worm), tunes eta toward P(G)/P(Z) = 1 during the first half of the thermalization (as qmc-worm), and
returns {name: (mean[T], error[T])} for E, C, X (= <sum (S+ + S-)>/N), k (events per site), PG, M, q0 and the
symmetrised group-pair Green's functions G<a>_<b> (and for the pyrochlore Gs, Gc, chiE, chi111), each by a
delete-one-bin jackknife over `nbins` equal bins (the ratio estimators divide by the Z-sector fraction). With a
projected magnetization (spec.mw set) also Mn = <sum_i mw_i S^z_i> / mnorm, chin = dMn/dh (for -h sum_i mw_i S^z_i
in H), dMndT and Sz<g> (<S^z> per site of group g), from time averages at spec.nmeas points per sweep.
lineflip=<p> turns on the world-line flips (qmc-worm lineflip=), fieldmove=<r> the local field-node moves (pair insert,
pair remove, node shift; qmc-worm fieldmove=)."""
import numpy as np

from . import Rng, Worm, WormTables


def jackknife(bins, f):
    """bins: (B, k) bin means; f(mean vector) -> scalar. Returns (value, error)."""
    B = len(bins)
    tot = bins.sum(0)
    full = f(tot / B)
    js = np.array([f((tot - bins[b]) / (B - 1)) for b in range(B)])
    return full, np.sqrt((B - 1) / B * np.sum((js - js.mean()) ** 2))


def derived(B, beta, N, names, group_names, pyrochlore=False, mnorm=1.0):
    """{name: (value, error)} of the physical estimators from raw per-bin means B (bins x obs_names())."""
    ix = {k: i for i, k in enumerate(names)}
    iZ, ieZ, ie2Z, ikZ, ixZ = (ix[k] for k in ("Z", "eZ", "e2Z", "kZ", "xZ"))
    out = {
        "E": jackknife(B, lambda m: m[ieZ] / m[iZ]),
        "C": jackknife(B, lambda m: beta * beta * N * (m[ie2Z] / m[iZ] - (m[ieZ] / m[iZ]) ** 2) - m[ikZ] / m[iZ]),
        "X": jackknife(B, lambda m: m[ixZ] / m[iZ]),
        "k": jackknife(B, lambda m: m[ikZ] / m[iZ]),
        "PG": jackknife(B, lambda m: 1 - m[iZ]),
        "M": jackknife(B, lambda m: m[ix["M"]]),
        "q0": jackknife(B, lambda m: m[ix["q0"]]),
    }
    g = lambda m, a, b: (m[ix[f"gZ{a}_{b}"]] + m[ix[f"gZ{b}_{a}"]]) / m[iZ]   # noqa: E731
    for i, a in enumerate(group_names):
        for b in group_names[i:]:
            out[f"G{a}_{b}"] = jackknife(B, lambda m, a=a, b=b: g(m, a, b))
    if pyrochlore:
        gn = group_names
        gs = lambda m: sum(g(m, a, a) for a in gn) / 4                                  # noqa: E731
        gc = lambda m: sum(g(m, a, b) for a in gn for b in gn if a != b) / 12          # noqa: E731
        out.update(Gs=jackknife(B, gs), Gc=jackknife(B, gc), chiE=jackknife(B, lambda m: 4 * gs(m) + 12 * gc(m)),
                   chi111=jackknife(B, lambda m: 4 / 3 * (gs(m) - gc(m))))
    if "Zm" in ix:
        out.update(projected(B, beta, N, names, group_names, mnorm))
    return out


def projected(B, beta, N, names, group_names, mnorm):
    """Mn, dMndT, chin and Sz<g> (value, error) from the raw per-bin means of a run with a projected magnetization:
    <M> = <Mbar>, dM/dT = beta^2 N (<Mbar e> - <Mbar><e>), dM/dh = beta mnorm (<Mbar^2> - <Mbar>^2) (qmc/worm.hpp)."""
    ix = {k: i for i, k in enumerate(names)}
    z, m1, m2, e1, me = (ix[k] for k in ("Zm", "MnZ", "Mn2Z", "EmZ", "MnEZ"))
    out = {"Mn": jackknife(B, lambda m: m[m1] / m[z]),
           "dMndT": jackknife(B, lambda m: beta * beta * N * (m[me] / m[z] - m[m1] * m[e1] / m[z] ** 2)),
           "chin": jackknife(B, lambda m: beta * mnorm * (m[m2] / m[z] - (m[m1] / m[z]) ** 2))}
    for a in group_names:
        out["Sz" + a] = jackknife(B, lambda m, i=ix["Sz" + a + "Z"]: m[i] / m[z])
    return out


def simulate(model, spec, Ts, sweeps, therm, steps, seed=1, stream=0, nbins=40, hex_rate=0.0, init=None, eta=1.0,
             check_every=0, tables=None, lineflip=0.0, fieldmove=0.0):
    tab = tables if tables is not None else WormTables(model, spec)
    names = tab.obs_names()
    N = tab.N
    gn = list(spec.group_names[: tab.ngroup])
    res, extra = {}, {"stats": [], "eta_beta_N": [], "line_stats": [], "field_stats": []}
    for k, T in enumerate(Ts):
        r = Rng(seed, (stream << 20) + k)
        w = Worm(tab, 1.0 / T)
        w.hex_rate = hex_rate
        w.lineflip_rate = lineflip
        w.fieldmove_rate = fieldmove
        occ = list(init) if init is not None else [int(r.uniform() < 0.5) for _ in range(N)]
        w.init(occ)
        w.eta = eta * tab.escale * T / N
        win = max(1, therm // 40)
        done = 0
        while done < therm // 2:                     # eta tuning, as qmc-worm
            n = min(win, therm // 2 - done)
            s = w.run(r, n, steps).reshape(n, -1)
            pz = s[:, 0].sum() * steps
            pg = steps * n - pz
            w.eta *= min(2.0, max(0.5, 1.0 / np.sqrt((pg + 1) / (pz + 1))))
            done += n
        w.run(r, therm - done, steps, measure=False, check_every=check_every)
        w.reset_stats()
        x = w.run(r, sweeps, steps, check_every=check_every).reshape(sweeps, -1)
        per = sweeps // nbins
        B = x[: per * nbins].reshape(nbins, per, -1).mean(1)
        d = derived(B, 1.0 / T, N, names, gn, spec.pyrochlore, spec.mnorm)
        for key, v in d.items():
            res.setdefault(key, ([], []))
            res[key][0].append(v[0])
            res[key][1].append(v[1])
        extra["stats"].append(w.stats())
        extra["line_stats"].append(w.line_stats())
        extra["field_stats"].append(w.field_stats())
        extra["eta_beta_N"].append(w.eta * N / T)
        e = w.check()
        if e:
            raise RuntimeError("Worm self-test failed: " + e)
    out = {k: (np.array(v[0]), np.array(v[1])) for k, v in res.items()}
    out.update(extra)
    out["tables"] = tab
    return out
