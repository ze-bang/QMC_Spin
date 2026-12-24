"""GFMC driver: initial walkers, the projection loop, estimators, run folder, checkpoint/restart.

Run folder (as the C++ programs; never overwritten, a finished folder is refused):
    manifest.json   build (python source commit + compiled core), config, problem, guide, device, memory plan
    bins.jsonl      one row per measured interval: log mean weight, mixed energy e_n, events, weight-ratio, ...
    summary.csv     E(L) per projection window L with its block-jackknife error, forward-walking rows
    result.json     everything in summary.csv plus flags, diagnostics, forward-walking/gradient estimates
    fw_cij.npz      forward-walking C_ij (only with fw_obs including cij)
    checkpoint.npz  while running (written atomically every checkpoint_every intervals; removed at the end)
A folder with a checkpoint and no summary is resumed from the checkpoint (bit-identical to an uninterrupted run on the
same device and build). Every run starts from walkers drawn with the suite's ice sampler (pyrochlore) or uniformly
random S^z states, never from tiled cell states (they froze the population).
"""
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

from . import backend
from .engine import Engine
from .estimators import ForwardWalker, blocking_audit, energy_table, estimate, halves, window_noise
from .guides import MonopolePenalty, Product, roles

DEFAULTS = dict(walkers=2048, dtau=0.1, n_eq=100, n_meas=1000, L=(0, 5, 10, 20, 40, 80), seed=0, gamma=0.0,
                nblock=20, init="ice", init_sweeps=10, sector=None, fw=(), fw_every=10, fw_L=20, fw_blocks=10,
                fw_obs=("cij",), grad=(), grad_every=5, grad_L=50, grad_blocks=10, device="auto",
                mem_budget=2 << 30, checkpoint_every=0, stop_after=0, allow_dirty=0, kmax_margin=1.5,
                kv_margin=1.5, callable_chunk=16384, heavy_tail_ratio=8.0, pop_bias_sd=1.0, quiet=0)


def source_commit():
    """git describe of the python source (the GFMC code), or None outside a checkout."""
    d = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # python/qmc_suite
    try:
        r = subprocess.run(["git", "-C", d, "describe", "--always", "--dirty", "--abbrev=7"], capture_output=True,
                           text=True, timeout=20)
        c = r.stdout.strip() or None
        if c and not c.endswith("-dirty"):                     # untracked source files count as dirty too
            st = subprocess.run(["git", "-C", d, "status", "--porcelain", "--", "."], capture_output=True, text=True,
                                timeout=20).stdout
            if any(line.strip().endswith(".py") for line in st.splitlines()):
                c += "-dirty"
        return c
    except (OSError, subprocess.SubprocessError):          # git missing, or slower than the timeout
        return None


def build_record():
    from .. import build_info
    core = build_info()
    src = source_commit()
    return {"commit": src or core["commit"], "dirty": bool(src and src.endswith("-dirty")) if src else core["dirty"],
            "core": core, "python_source": src}


# ----------------------------------------------------------------------------------------------- initial walkers
def initial_walkers(problem, M, seed, init="ice", sweeps=10, sector=None):
    """(M, N) int8. 'ice' (pyrochlore): independent draws of the suite's ice sampler (one chain, `sweeps` x N/2 loop
    moves between walkers, winding loops included unless a sector is fixed; loop-flip models default to sector
    (0,0,0)). 'random' or non-pyrochlore: uniformly random states with S^z = 0 (or random spins without S^z
    conservation)."""
    from .. import IceSampler, Rng
    cl = problem.cluster
    n = problem.n
    if problem.ice and sector is None:
        sector = (0, 0, 0)
    if init == "ice" and cl.lattice == "pyrochlore":
        s = IceSampler(cl)
        rng = Rng(int(seed), 0x6766)                     # stream 'gf'
        sec = [] if sector is None else [int(v) for v in sector]
        if not s.sample(rng, max(20, sweeps), sec):
            raise RuntimeError(f"ice sampler could not reach sector {sector}")
        X = np.empty((M, n), np.int8)
        for w in range(M):
            s.sample(rng, sweeps, sec)
            X[w] = s.spins
        return X
    if problem.ice:
        raise ValueError("loop-flip (ice-manifold) models need init=ice on a pyrochlore cluster")
    g = np.random.Generator(np.random.PCG64([int(seed), 0x6766]))
    if problem.sz_conserved:
        n_up = n // 2
        X = -np.ones((M, n), np.int8)
        for w in range(M):
            X[w, g.permutation(n)[:n_up]] = 1
        return X
    return (2 * g.integers(0, 2, size=(M, n)) - 1).astype(np.int8)


# ----------------------------------------------------------------------------------------------- diagonal observables
def diag_observable(problem, name):
    """(function Xe -> (m, P) values in jax, P, kind) for a forward-walking observable name."""
    jax = backend.jax_module()
    jnp = jax.numpy
    cl, n = problem.cluster, problem.n
    if name == "cij":
        return None, n, "cij"
    if name == "mono":
        if cl.lattice != "pyrochlore":
            raise ValueError("mono needs a pyrochlore cluster")
        T = jnp.asarray(np.asarray(cl.tets))
        return (lambda Xe: ((Xe[:, T].sum(-1) != 0).mean(1, keepdims=True)).astype(jnp.float64)), 1, "vec"
    if name == "flip":
        from . import geometry as geo
        hx = jnp.asarray(np.array(geo.hexagons(cl)))
        alt = jnp.asarray(geo.alternating(6).astype(np.float32))
        return (lambda Xe: (jnp.abs((Xe[:, hx] * alt).sum(-1)) == 6).mean(1, keepdims=True).astype(jnp.float64)), \
            1, "vec"
    if name.startswith("sq:"):
        qs = np.array([[float(v) for v in q.split(",")] for q in name[3:].split(";")]) * 2 * np.pi
        ph = jnp.asarray(np.asarray(cl.pos) @ qs.T)                       # (n, nq)
        c, s = jnp.cos(ph), jnp.sin(ph)

        def f(Xe):
            x = Xe[:, :n].astype(jnp.float64)
            return ((x @ c) ** 2 + (x @ s) ** 2) / (4.0 * n)
        return f, len(qs), "vec"
    raise ValueError(f"unknown forward-walking observable {name!r} (cij, mono, flip, sq:qx,qy,qz;...)")


# ----------------------------------------------------------------------------------------------- the run
def config_hash(cfg, problem, guide):
    keep = {k: v for k, v in cfg.items() if k not in ("stop_after", "checkpoint_every", "quiet", "device",
                                                      "mem_budget", "allow_dirty")}
    s = json.dumps({"cfg": keep, "model": problem.hash, "problem": problem.label, "guide": guide.label},
                   sort_keys=True, default=str)
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def _atomic_npz(path, **arrs):
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrs)
    os.replace(tmp, path)


def run(problem, guide, out, X0=None, **kw):
    """Run GFMC into the folder `out`; returns the result dict (None if stopped by stop_after).
    X0: optional (walkers, N) array of +-1 starting configurations, for guides that vanish outside a known support
    (e.g. a project's reference state, whose own sampler draws them); the default start is initial_walkers(). The
    starting set enters the configuration hash as init = 'given:<sha256 prefix>'."""
    cfg = dict(DEFAULTS)
    unknown = set(kw) - set(cfg)
    if unknown:
        raise ValueError(f"unknown options {sorted(unknown)}")
    cfg.update(kw)
    if X0 is not None:
        X0 = np.ascontiguousarray(np.asarray(X0), dtype=np.int8)
        if X0.shape != (int(cfg["walkers"]), problem.n) or not np.all(np.abs(X0) == 1):
            raise ValueError(f"X0 must be ({int(cfg['walkers'])}, {problem.n}) of +-1 spins; got {X0.shape}")
        cfg["init"] = "given:" + hashlib.sha256(X0.tobytes()).hexdigest()[:16]
    for k in ("L", "fw", "grad", "fw_obs"):
        cfg[k] = tuple(cfg[k]) if not isinstance(cfg[k], str) else tuple(x for x in cfg[k].split(",") if x)
    cfg["L"] = tuple(int(v) for v in cfg["L"])
    cfg["fw"], cfg["grad"] = tuple(int(v) for v in cfg["fw"]), tuple(int(v) for v in cfg["grad"])
    say = (lambda *a: None) if cfg["quiet"] else (lambda *a: print(*a, flush=True))
    t0 = time.time()
    build = build_record()
    if build["dirty"] and not int(cfg["allow_dirty"]):
        raise RuntimeError(f"dirty source tree ({build['commit']}): commit first or pass allow_dirty=1")
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "summary.csv")):
        raise FileExistsError(f"{out} holds a finished run; run folders are never overwritten")
    ck_path = os.path.join(out, "checkpoint.npz")
    chash = config_hash(cfg, problem, guide)
    ck = None
    if os.path.exists(ck_path):
        ck = dict(np.load(ck_path, allow_pickle=False))
        if str(ck["config_hash"]) != chash:
            raise RuntimeError(f"{out}: the checkpoint belongs to a different configuration; use a new folder")
    flags = []
    imp, node = roles(guide)
    for g in (imp, node):
        if isinstance(g, MonopolePenalty) and g.b:
            flags.append("pair-binding")
    M = int(cfg["walkers"])
    eng = Engine(problem, guide, M, cfg["dtau"], cfg["gamma"], cfg["kmax_margin"], cfg["kv_margin"],
                 int(cfg["mem_budget"]), cfg["device"], grad=bool(cfg["grad"]), callable_chunk=cfg["callable_chunk"])
    jax = eng.jax
    if ck is None:
        if X0 is None:
            X0 = initial_walkers(problem, M, cfg["seed"], cfg["init"], int(cfg["init_sweeps"]), cfg["sector"])
        eng.size(X0)
        ET = eng.compile(X0)
        key = jax.random.fold_in(jax.random.PRNGKey(int(cfg["seed"])), 1000)
        n0 = 0
    else:
        X0 = ck["X"]
        eng.Kc, eng.mc = int(ck["Kc"]), int(ck["mc"])
        ET = eng.compile(X0, ET=float(ck["ET"]), Kv=int(ck["Kv"]) if eng.separate_G else None, mc=int(ck["mc"]))
        key = jax.numpy.asarray(ck["key"])
        n0 = int(ck["n"])
    mem = eng.memory_report()
    manifest = {"program": "qmc-gfmc", "build": build, "config": {k: (list(v) if isinstance(v, tuple) else v)
                                                                   for k, v in cfg.items()},
                "config_hash": chash, "problem": problem.describe(), "guide": {"label": guide.label,
                "signed": bool(node.signed), "params": guide.params() if hasattr(guide, "params") else {},
                "node": node.label, "importance": imp.label}, "device": eng.platform,
                "versions": backend.versions(), "memory": mem, "E_T": ET, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if ck is None:
        json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), indent=1, default=str)
    say(f"# build: qmc-gfmc commit={build['commit']} device={eng.platform}")
    say(f"# {problem.label} N={problem.n} guide={guide.label} M={M} dtau={cfg['dtau']} gamma={cfg['gamma']} "
        f"Kc={eng.Kc} Kv={eng.Kv} chunk={eng.mc} E_T={ET:.6f}" + (f" resume at interval {n0}" if ck else ""))
    n_eq, n_meas = int(cfg["n_eq"]), int(cfg["n_meas"])
    n_tot = n_eq + n_meas
    every = int(cfg["checkpoint_every"]) or max(50, n_tot // 10)
    series = {k: [] for k in ("lwbar", "emix", "nev", "w_ratio", "vfrac", "nvalid")}
    fws = []
    if cfg["fw"]:
        for name in cfg["fw_obs"]:
            f, P, kind = diag_observable(problem, name)
            fws.append((ForwardWalker(name, cfg["fw"], cfg["fw_every"], cfg["fw_blocks"], n_meas, cfg["fw_L"], kind,
                                      P), f))
    gw = None
    if cfg["grad"]:
        gw = ForwardWalker("grad", cfg["grad"], cfg["grad_every"], cfg["grad_blocks"], n_meas, cfg["grad_L"], "vec",
                           len(eng.grad_names), pure_label="gradient")
    if ck is not None:
        for k in series:
            series[k] = [int(v) if k == "nev" else float(v) for v in ck["s_" + k]]
        for fw, _ in fws:
            fw.load({k[len("fw_" + fw.name + "_"):]: ck[k] for k in ck if k.startswith("fw_" + fw.name + "_")})
        if gw is not None:
            gw.load({k[len("gw_"):]: ck[k] for k in ck if k.startswith("gw_")})
    jnp = jax.numpy
    Xe = eng.to_device(X0)
    acc_cij = jax.jit(lambda t, p: (t.T * p) @ t)
    acc_vec = jax.jit(lambda t, p: p @ t)
    max_vfrac = 0.0
    for n in range(n0, n_tot):
        if cfg["stop_after"] and n == int(cfg["stop_after"]) and n > n0:
            _save(ck_path, eng, Xe, key, n, ET, chash, series, fws, gw)
            say(f"# stopped after {n} intervals (checkpoint written)")
            return None
        if n > n0 and n % every == 0:
            _save(ck_path, eng, Xe, key, n, ET, chash, series, fws, gw)
        key, k1, k2 = jax.random.split(key, 3)
        r = eng.interval(Xe, k1)
        if int(r["cmax"]) > eng.Kc:
            raise RuntimeError(f"a walker had {int(r['cmax'])} valid moves > Kc = {eng.Kc}: rerun with a larger "
                               f"kmax_margin (now {cfg['kmax_margin']})")
        if eng.separate_G and int(r["vmax"]) > eng.Kv:
            raise RuntimeError(f"a walker had {int(r['vmax'])} sign-violating moves > Kv = {eng.Kv}: rerun with a "
                               f"larger kv_margin (now {cfg['kv_margin']})")
        logw = np.asarray(r["logw"])
        w = np.exp(logw - logw.max())
        EL = np.asarray(r["EL"])
        e = float((w * EL).sum() / w.sum())
        Xn, lw, idx = eng.reconfigure(r["Xe"], r["logw"], k2)
        if n >= n_eq:
            m = n - n_eq
            series["lwbar"].append(float(lw))
            series["emix"].append(e)
            series["nev"].append(int(r["nev"]))
            series["w_ratio"].append(float(w.max() / w.mean()))
            vadd, tp = np.asarray(r["vadd"]), np.asarray(r["tp"])
            den = (w * (tp + vadd)).sum()
            vf = float((w * vadd).sum() / den) if den > 0 else 0.0
            max_vfrac = max(max_vfrac, vf)
            series["vfrac"].append(vf)
            series["nvalid"].append(float((w * np.asarray(r["cnt"])).sum() / w.sum()))
            if fws or gw is not None:
                p = jnp.asarray(w / w.sum())
                for fw, f in fws:
                    logG = float(np.sum(series["lwbar"][m - fw.L:])) if m >= fw.L else None
                    tags = None
                    if fw.wants_tags(m):
                        tags = r["Xe"][:, :problem.n].astype(jnp.float32) if fw.kind == "cij" else f(r["Xe"])
                    fw.step(m, tags, p, logG, idx, acc_cij if fw.kind == "cij" else acc_vec)
                if gw is not None:
                    logG = float(np.sum(series["lwbar"][m - gw.L:])) if m >= gw.L else None
                    tags = eng.grad_obs(r["Xe"]) if gw.wants_tags(m) else None
                    gw.step(m, tags, p, logG, idx, acc_vec)
        Xe = Xn
        if (n + 1) % max(50, n_tot // 20) == 0:
            msg = f"  interval {n + 1:6d}  e_n={e:+.6f}  events={int(r['nev'])}"
            if len(series["emix"]) > 60:
                msg += "  " + "  ".join(f"E(L={L})={estimate(series['lwbar'], series['emix'], L)[0]:+.6f}"
                                        for L in (cfg["L"][0], cfg["L"][-1]) if len(series["emix"]) > L + 40)
            say(msg + f"  [{time.time() - t0:.0f}s]")
    # ------------------------------------------------------------------ results
    lw, em = np.array(series["lwbar"]), np.array(series["emix"])
    rows, tau = energy_table(lw, em, cfg["L"], cfg["dtau"], int(cfg["nblock"]))
    wr = float(np.mean(series["w_ratio"]))
    if wr > float(cfg["heavy_tail_ratio"]):
        flags.append("heavy-tail")
    if max_vfrac > 0:
        flags.append("fixed-node")
    if cfg["gamma"]:
        flags.append("gamma")
    Lq = cfg["L"][-1]
    (h1, e1), (h2, e2) = halves(lw, em, Lq)
    if np.isfinite(e1) and np.isfinite(e2) and abs(h1 - h2) > 3 * np.hypot(e1, e2):
        flags.append("not-equilibrated")
    if np.isfinite(tau) and n_meas / (2 * tau) < 50:
        flags.append("few-independent")
    sd_lg, ess_g = window_noise(lw, Lq)
    if np.isfinite(sd_lg) and sd_lg > float(cfg["pop_bias_sd"]):
        flags.append("population-bias")
    kind = ("exact (no sign-violating move met)" if max_vfrac == 0 else
            "H^gamma ground energy E(gamma) >= E_FN" if cfg["gamma"] else "fixed-node upper bound E_FN >= E0")
    res = {"E": rows, "tau_int_emix": tau, "estimate_kind": kind, "flags": flags, "E_T": ET,
           "w_ratio_mean": wr, "w_ratio_max": float(np.max(series["w_ratio"])),
           "violating_fraction_mean": float(np.mean(series["vfrac"])), "events_per_interval": float(np.mean(series["nev"])),
           "nvalid_mean": float(np.mean(series["nvalid"])), "sd_lwbar": float(np.std(lw)),
           "sd_log_gamma": sd_lg, "ess_gamma_share": ess_g, "window_L": int(Lq),
           "blocking": {str(k): v for k, v in blocking_audit(lw, em, Lq).items()},
           "halves": [[h1, e1], [h2, e2]], "seconds": time.time() - t0, "memory": mem, "device": eng.platform,
           "build": build["commit"]}
    fw_out = {}
    for fw, _ in fws + ([(gw, None)] if gw is not None else []):
        rs = fw.result()
        lst = []
        for x in rs:
            d = {"K": x["K"], "label": x["label"], "tau": x["K"] * cfg["dtau"], "count": x["count"]}
            if x["value"] is not None and fw.kind == "vec":
                d["value"], d["error"] = np.asarray(x["value"]).tolist(), np.asarray(x["error"]).tolist()
                if fw.name == "grad":
                    d["names"] = eng.grad_names
            lst.append(d)
        fw_out[fw.name] = lst
        if fw.kind == "cij":
            arrs = {f"C_K{x['K']}": x["value"] for x in rs if x["value"] is not None}
            arrs.update({f"Cerr_K{x['K']}": x["error"] for x in rs if x["value"] is not None})
            arrs.update({f"Cblocks_K{x['K']}": x["blocks"].astype(np.float32) for x in rs if x["value"] is not None})
            np.savez(os.path.join(out, "fw_cij.npz"), K=np.array(fw.Ks), labels=np.array([fw.label(K) for K in fw.Ks]),
                     **arrs)
    res["forward_walking"] = fw_out
    with open(os.path.join(out, "bins.jsonl"), "w") as fh:
        for i in range(len(em)):
            fh.write(json.dumps({"bin": i, **{k: series[k][i] for k in series}}) + "\n")
    lines = ["name,L,tau,value,error,tau_int,label,flags"]
    for r_ in rows:
        lines.append(f"E,{r_['L']},{r_['tau_proj']:.6g},{r_['E']:.12g},{r_['err']:.6g},{tau:.4g},mixed-energy,"
                     f"{'|'.join(flags)}")
    for name, lst in fw_out.items():
        for d in lst:
            if "value" in d and len(d["value"]) <= 16:
                for j, (v, e_) in enumerate(zip(d["value"], d["error"])):
                    nm = d.get("names", [f"{name}{j}"])[j] if name == "grad" else (name if len(d["value"]) == 1
                                                                                     else f"{name}{j}")
                    lines.append(f"{nm},{d['K']},{d['tau']:.6g},{v:.12g},{e_:.6g},,{d['label']},")
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1, default=_json)
    with open(os.path.join(out, "summary.csv"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    if os.path.exists(ck_path):
        os.remove(ck_path)
    for r_ in rows:
        say(f"  L={r_['L']:>4d} (tau_proj={r_['tau_proj']:8.3f}): E = {r_['E']:.8f} +- {r_['err']:.8f}")
    say(f"  tau_int(e_n) = {tau:.1f} intervals; w ratio mean {wr:.2f}; violating fraction {res['violating_fraction_mean']:.3e};"
        f" flags {flags}; {kind}  [{res['seconds']:.0f}s]")
    return res


def _json(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _save(path, eng, Xe, key, n, ET, chash, series, fws, gw):
    arr = {"X": np.asarray(Xe)[:, :eng.p.n].astype(np.int8), "key": np.asarray(key), "n": n, "ET": ET,
           "config_hash": chash, "Kc": eng.Kc, "Kv": eng.Kv or 0, "mc": eng.mc}
    for k, v in series.items():
        arr["s_" + k] = np.asarray(v, np.float64)
    for fw, _ in fws:
        for k, v in fw.state().items():
            arr[f"fw_{fw.name}_{k}"] = np.asarray(v)
    if gw is not None:
        for k, v in gw.state().items():
            arr[f"gw_{k}"] = np.asarray(v)
    _atomic_npz(path, **arr)


def dry_run(problem, guide, **kw):
    """Plan without running: candidate caps, table sizes, walker chunk and the memory estimate."""
    cfg = dict(DEFAULTS)
    cfg.update(kw)
    M = int(cfg["walkers"])
    eng = Engine(problem, guide, M, cfg["dtau"], cfg["gamma"], cfg["kmax_margin"], cfg["kv_margin"],
                 int(cfg["mem_budget"]), cfg["device"], grad=bool(cfg["grad"]))
    X0 = initial_walkers(problem, min(M, 256), cfg["seed"], cfg["init"], int(cfg["init_sweeps"]), cfg["sector"])
    eng.size(X0)
    rep = eng.memory_report()
    rep["problem"] = problem.describe()
    rep["guide"] = guide.label
    rep["note"] = "Kc from the first 256 walkers; Kv (separate node guide) is set at compile time"
    return rep


if __name__ == "__main__":  # pragma: no cover
    sys.exit("use `qmc gfmc run ...`")
