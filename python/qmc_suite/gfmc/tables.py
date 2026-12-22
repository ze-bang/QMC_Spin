"""Move x feature tables: for every move k, the features whose support it touches and the shared sites, so the change
of every local feature under a move costs O(shared sites) per walker."""
import numpy as np

from .guides import LIN, Features


class FeatureSet:
    """Features padded with one dummy feature (index F: support = the dummy site N, weights 0, kind LIN) and the
    per-role coefficient vectors (length F + 1)."""

    def __init__(self, feats: Features, n, coef=None):
        F, S = feats.sites.shape if feats.size else (0, 1)
        self.F, self.n = F, n
        sites = np.where(feats.sites >= 0, feats.sites, n) if F else np.zeros((0, 1), np.int64)
        self.sites = np.concatenate([sites, np.full((1, S), n)]).astype(np.int32)
        self.w1 = np.concatenate([feats.w1, np.zeros((1, S))]).astype(np.float32)
        self.w2 = np.concatenate([feats.w2, np.zeros((1, S))]).astype(np.float32)
        self.kind = np.concatenate([feats.kind, [LIN]]).astype(np.int32)
        self.length = np.concatenate([feats.length, [1.0]]).astype(np.float32)
        coef = coef or {}
        self.coef = {k: np.concatenate([np.asarray(v, np.float64), [0.0]]) for k, v in coef.items()}
        self.param = np.concatenate([feats.param, [-1]]).astype(np.int32)
        self.cbase = np.concatenate([feats.cbase, [0.0]])
        self.pnames = feats.pnames
        self.feats = feats


class DeltaTable:
    """AF (K, Kf) affected features (pad = F), SS (K, Kf, Ssh) shared sites (pad = n), SW1/SW2 their weights in the
    feature (pad 0). extra[k] = list of (feature, coef_before, coef_after) for environment terms: those features are
    included even without shared sites, and EB/EA (K, Kf) hold their coefficients."""

    def __init__(self, fs: FeatureSet, msites, mpat, extra=None):
        n, F = fs.n, fs.F
        inc = [[] for _ in range(n + 1)]
        for f in range(F):
            for p, s in enumerate(fs.sites[f]):
                if s < n and (fs.w1[f, p] != 0 or fs.w2[f, p] != 0):
                    inc[s].append((f, p))
        K = len(msites)
        per = []
        listed = None if extra is None else [{f for f, _, _ in extra[k]} for k in range(K)]
        for k in range(K):
            d = {}
            for s, pt in zip(msites[k], mpat[k]):
                if pt == 0:
                    continue
                for f, p in inc[s]:
                    if listed is None or f in listed[k]:          # environment tables: only the listed features
                        d.setdefault(f, []).append(p)
            ex = {}
            if extra is not None:
                for f, cb, ca in extra[k]:
                    d.setdefault(f, [])
                    ex[f] = (ex.get(f, (0.0, 0.0))[0] + cb, ex.get(f, (0.0, 0.0))[1] + ca)
            per.append((d, ex))
        # a feature whose whole support is flipped by the move changes by dS = -2 S (FULL): no shared-site list
        nsup = [(fs.w1[f] != 0) | (fs.w2[f] != 0) for f in range(F)]
        full = [{f for f, ps in d.items() if ps and len(ps) == int(nsup[f].sum())} for d, _ in per]
        Kf = max([len(d) for d, _ in per] + [1])
        Ssh = max([len(v) for (d, _), fl in zip(per, full) for f, v in d.items() if f not in fl] + [1])
        self.FULL = np.zeros((K, Kf), np.float32)
        self.AF = np.full((K, Kf), F, np.int32)
        self.SS = np.full((K, Kf, Ssh), n, np.int32)
        self.SW1 = np.zeros((K, Kf, Ssh), np.float32)
        self.SW2 = np.zeros((K, Kf, Ssh), np.float32)
        self.EB = np.zeros((K, Kf))
        self.EA = np.zeros((K, Kf))
        for k, (d, ex) in enumerate(per):
            for a, (f, ps) in enumerate(sorted(d.items())):
                self.AF[k, a] = f
                if f in full[k]:
                    self.FULL[k, a] = 1.0
                    ps = []
                for q, p in enumerate(ps):
                    self.SS[k, a, q] = fs.sites[f, p]
                    self.SW1[k, a, q] = fs.w1[f, p]
                    self.SW2[k, a, q] = fs.w2[f, p]
                if f in ex:
                    self.EB[k, a], self.EA[k, a] = ex[f]
        self.Kf, self.Ssh = Kf, Ssh
        self.has_env = extra is not None
