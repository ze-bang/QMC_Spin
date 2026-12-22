"""GFMC estimators: the population-corrected mixed energy E(L) (Calandra Buonaura and Sorella 1998) with a block
jackknife, the tau_int audit, and forward walking for pure expectations of diagonal operators."""
import numpy as np

from ..analysis import sokal_tau


def log_gamma(lwbar, L):
    """log Gamma_i = sum_{j=0..L} log wbar_{i-j} for i >= L."""
    cs = np.concatenate([[0.0], np.cumsum(lwbar)])
    return np.array([cs[i + 1] - cs[i - L] for i in range(L, len(lwbar))])


def estimate(lwbar, emix, L, nblock=20):
    """E(L) = sum_i Gamma_i e_i / sum_i Gamma_i over intervals i >= L (every correction product has its L + 1
    factors) and its block-jackknife error over nblock consecutive blocks."""
    lwbar, emix = np.asarray(lwbar, float), np.asarray(emix, float)
    if len(emix) <= L + nblock:
        return np.nan, np.nan
    lg = log_gamma(lwbar, L)
    e = emix[L:]
    g = np.exp(lg - lg.max())
    E = float((g * e).sum() / g.sum())
    b = np.array_split(np.arange(len(e)), nblock)
    num = np.array([(g[i] * e[i]).sum() for i in b])
    den = np.array([g[i].sum() for i in b])
    jk = (num.sum() - num) / (den.sum() - den)
    err = float(np.sqrt((nblock - 1) * ((jk - jk.mean()) ** 2).mean()))
    return E, err


def window_noise(lwbar, L):
    """Noise of the population-control correction at window L: (sd over intervals of log Gamma_i, the effective share
    (sum Gamma)^2 / (n sum Gamma^2) of the intervals carrying E(L)). With sd >~ 1 a few intervals carry the ratio
    estimate, so the L-window cannot remove the finite-population bias in practice and E(L) stays above E0 (seen
    on chains of 32-128 sites with a uniform guide and 1024 walkers, sd 1.6-12, 2.5-4.9 sigma high; every run with
    sd <= 0.9 agreed with its exact value). More walkers or a better importance guide lower it; a shorter dtau lowers
    the weight spread within an interval."""
    lwbar = np.asarray(lwbar, float)
    if len(lwbar) <= L + 1:
        return np.nan, np.nan
    lg = log_gamma(lwbar - lwbar.mean(), L)
    g = np.exp(lg - lg.max())
    return float(lg.std()), float(g.sum() ** 2 / (len(g) * (g ** 2).sum()))


def energy_table(lwbar, emix, Ls, dtau, nblock=20):
    tau = sokal_tau(emix) if len(emix) > 10 else np.nan
    rows = []
    for L in Ls:
        E, err = estimate(lwbar, emix, L, nblock)
        rows.append({"L": int(L), "tau_proj": L * dtau, "E": E, "err": err})
    return rows, tau


def blocking_audit(lwbar, emix, L, nblocks=(10, 20, 40, 80, 160)):
    """Jackknife errors of E(L) at several block numbers: if they grow with longer blocks, 20 blocks is too few."""
    return {nb: estimate(lwbar, emix, L, nb)[1] for nb in nblocks if len(emix) > L + nb}


def halves(lwbar, emix, L, nblock=10):
    """E(L) of the first and second halves (an equilibration check)."""
    n = len(emix) // 2
    return estimate(lwbar[:n], emix[:n], L, nblock), estimate(lwbar[n:], emix[n:], L, nblock)


class ForwardWalker:
    """Pure estimator <Phi|O|Phi>/<Phi|Phi> of a diagonal observable by forward walking. At every `every`-th measured
    interval the walkers' tags (their configurations, kind 'cij', or their values O(x), kind 'vec') are taken before
    resampling; the tags follow their walkers through every later reconfiguration, and K intervals later they are
    averaged with the walkers' weights then. Each estimate is weighted with the population-control factor Gamma over
    the last L intervals and accumulated per block (by birth interval) for a jackknife.
    K = 0 is the MIXED estimator <psi_T|O|Phi>/<psi_T|Phi>: it is labelled 'mixed', never 'pure' or 'gradient'."""

    def __init__(self, name, Ks, every, nblock, n_meas, L, kind, size, pure_label="pure"):
        self.name, self.Ks, self.every, self.nblock, self.L = name, sorted(set(int(k) for k in Ks)), int(every), \
            int(nblock), int(L)
        self.kind, self.size, self.pure_label = kind, int(size), pure_label
        self.block_len = -(-int(n_meas) // self.nblock)
        shape = (size, size) if kind == "cij" else (size,)
        self.snaps = []                                    # [birth, tags]
        self.lg = np.full((len(self.Ks), self.nblock), -np.inf)
        self.num = np.zeros((len(self.Ks), self.nblock) + shape)
        self.den = np.zeros((len(self.Ks), self.nblock))
        self.count = np.zeros(len(self.Ks), np.int64)

    def label(self, K):
        return "mixed" if K == 0 else self.pure_label

    def wants_tags(self, m):
        return m % self.every == 0

    def step(self, m, tags, p, logG, idx, accumulate):
        """m: measured interval; tags (new snapshot or None); p (M,) normalized weights at interval end; logG the
        population factor (None before L intervals); idx the resampling indices; accumulate(tags, p) -> array."""
        if tags is not None:
            self.snaps.append([m, tags])
        if logG is not None:
            for birth, t in self.snaps:
                K = m - birth
                if K not in self.Ks:
                    continue
                k = self.Ks.index(K)
                b = min(birth // self.block_len, self.nblock - 1)
                if logG > self.lg[k, b]:
                    s = np.exp(self.lg[k, b] - logG) if np.isfinite(self.lg[k, b]) else 0.0
                    self.num[k, b] *= s
                    self.den[k, b] *= s
                    self.lg[k, b] = logG
                g = np.exp(logG - self.lg[k, b])
                self.num[k, b] += g * np.asarray(accumulate(t, p), np.float64)
                self.den[k, b] += g
                self.count[k] += 1
        Kmax = self.Ks[-1]
        self.snaps = [[b, t[idx]] for b, t in self.snaps if m - b < Kmax]

    def result(self):
        """Per lag K: estimate, jackknife error over blocks, per-block estimates."""
        out = []
        for k, K in enumerate(self.Ks):
            ok = self.den[k] > 0
            if not ok.any():
                out.append(dict(K=K, label=self.label(K), count=int(self.count[k]), value=None, error=None))
                continue
            top = self.lg[k, ok].max()
            sc = np.exp(self.lg[k, ok] - top)
            num = self.num[k, ok] * sc.reshape((-1,) + (1,) * (self.num.ndim - 2))
            den = self.den[k, ok] * sc
            val = num.sum(0) / den.sum()
            nb = int(ok.sum())
            if nb > 1:
                jk = (num.sum(0) - num) / (den.sum() - den).reshape((-1,) + (1,) * (num.ndim - 1))
                err = np.sqrt((nb - 1) * ((jk - jk.mean(0)) ** 2).mean(0))
            else:
                err = np.full_like(val, np.nan)
            blocks = self.num[k] / np.where(self.den[k] > 0, self.den[k], np.nan).reshape(
                (-1,) + (1,) * (self.num.ndim - 2))
            out.append(dict(K=K, label=self.label(K), count=int(self.count[k]), value=val, error=err, blocks=blocks))
        return out

    def state(self):
        return {"snap_births": np.array([b for b, _ in self.snaps], np.int64),
                "snap_tags": np.stack([t for _, t in self.snaps]) if self.snaps else np.zeros((0,)),
                "lg": self.lg, "num": self.num, "den": self.den, "count": self.count}

    def load(self, st):
        births = st["snap_births"]
        self.snaps = [[int(b), st["snap_tags"][i]] for i, b in enumerate(births)]
        self.lg, self.num, self.den, self.count = st["lg"], st["num"], st["den"], st["count"]
