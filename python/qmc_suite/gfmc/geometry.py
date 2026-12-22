"""Geometry helpers for GFMC on the shared lattice layer: loops by class, eight-loop inner bonds, edge-sharing
hexagons, second-neighbour tetrahedra, and the pi-flux sign rule f (sum_{i in hexagon} f_i = 1 mod 2)."""
import numpy as np

# loop type codes of the lattice layer (docs/conventions.md): 0 hexagon, 1 eight, 2 ten site-sharing, 3 ten chain
HEX, EIGHT, TEN_SITE, TEN_CHAIN = 0, 1, 2, 3
# the bulk model's order of loop classes (hex, eight, chain, site) -> suite codes
BULK_CLASSES = ("hex", "eight", "chain", "site")
BULK_CODE = {"hex": HEX, "eight": EIGHT, "chain": TEN_CHAIN, "site": TEN_SITE}


def _key(cl):
    return (cl.lattice, tuple(tuple(r) for r in cl.M))


_LOOPS = {}


def loops(cl, max_len=10, contractible=True):
    """Contractible loops (sites in cyclic order, type code) of length <= max_len, cached per cluster."""
    k = (_key(cl), max_len)
    if k not in _LOOPS:
        _LOOPS[k] = [(list(lp.sites), int(lp.type)) for lp in cl.loops(max_len) if not (contractible and lp.winding)]
    return _LOOPS[k]


def hexagons(cl):
    return [s for s, t in loops(cl, 6) if t == HEX]


def alternating(n):
    return np.where(np.arange(n) % 2 == 0, 1, -1).astype(np.int8)


def edge_sharing(hexes):
    """For every hexagon, the hexagons sharing exactly two sites with it (its edge-sharing neighbours, nu in the
    bulk model's seventh-order hexagon term)."""
    sets = [frozenset(h) for h in hexes]
    by_site = {}
    for k, h in enumerate(hexes):
        for s in h:
            by_site.setdefault(s, []).append(k)
    out = []
    for k, h in enumerate(hexes):
        cand = {j for s in h for j in by_site[s] if j != k}
        out.append(sorted(j for j in cand if len(sets[j] & sets[k]) == 2))
    return out


def eight_inner_bonds(cl, eight_loop):
    """The two inner bonds of an eight-site loop c = a XOR b (a, b hexagons sharing an edge): the shared edges a & b.
    They are off the loop."""
    hexes = hexagons(cl)
    c = frozenset(eight_loop)
    by_site = {}
    for k, h in enumerate(hexes):
        for s in h:
            by_site.setdefault(s, []).append(k)
    cand = sorted({k for s in c for k in by_site.get(s, [])})
    hs = [frozenset(hexes[k]) for k in cand]
    inner = []
    for i in range(len(hs)):
        for j in range(i + 1, len(hs)):
            if (hs[i] ^ hs[j]) == c and len(hs[i] & hs[j]) == 2:
                inner.append(tuple(sorted(hs[i] & hs[j])))
    return inner


def tet_neighbours(cl):
    """nb[t] = tetrahedra sharing a site with t; d2[t] = second neighbours (sharing a neighbouring tet, not a site)."""
    tets = [list(t) for t in cl.tets]
    st = [list(x) for x in cl.site_tets]
    nb = [set() for _ in tets]
    for a, b in st:
        nb[a].add(b)
        nb[b].add(a)
    d2 = [sorted(set().union(*(nb[u] for u in nb[t])) - {t} - nb[t]) for t in range(len(tets))]
    return [sorted(s) for s in nb], d2


def gf2_solve(A, b):
    """Solve A f = b over GF(2) by reduced row echelon form with free variables 0 (the solution then depends only on
    the column order, not on the row order). Returns (f, rank), f None if inconsistent."""
    A = (np.asarray(A, np.uint8) % 2).copy()
    b = (np.asarray(b, np.uint8) % 2).copy()
    m, n = A.shape
    Ab = np.packbits(np.concatenate([A, b[:, None]], 1), axis=1)   # rows as bit strings, column n = rhs
    piv, r = [], 0
    for c in range(n):
        byte, bit = divmod(c, 8)
        colbits = (Ab[r:, byte] >> (7 - bit)) & 1
        nz = np.flatnonzero(colbits)
        if len(nz) == 0:
            continue
        p = r + nz[0]
        if p != r:
            Ab[[r, p]] = Ab[[p, r]]
        rows = np.flatnonzero((Ab[:, byte] >> (7 - bit)) & 1)
        rows = rows[rows != r]
        if len(rows):
            Ab[rows] ^= Ab[r]
        piv.append(c)
        r += 1
        if r == m:
            break
    full = np.unpackbits(Ab, axis=1)[:, : n + 1]
    if np.any(full[r:, n]):
        return None, r
    f = np.zeros(n, np.uint8)
    for i, c in enumerate(piv):
        f[c] = full[i, n]
    return f, r


def sign_rule_f(cl, order=None):
    """The pi-flux sign rule: f in {0,1}^N with sum_{i in h} f_i = 1 (mod 2) for every
    hexagon, so U = (-1)^{f.n} maps every hexagon flip O_h to -O_h. The particular solution (free variables 0) depends
    on the column order: `order` lists the suite site of each column (pass cl.site_order("primitive_scan") for the
    f of that column order, in suite indices). Returns f indexed by suite site."""
    hexes = hexagons(cl)
    n = cl.n
    order = list(range(n)) if order is None else [int(x) for x in order]
    col = {s: k for k, s in enumerate(order)}
    A = np.zeros((len(hexes), n), np.uint8)
    for k, h in enumerate(hexes):
        A[k, [col[s] for s in h]] = 1
    fcol, _ = gf2_solve(A, np.ones(len(hexes), np.uint8))
    if fcol is None:
        raise ValueError("no pi-flux sign rule on this cluster (the hexagon parity equations are inconsistent)")
    f = np.zeros(n, np.int64)
    for k, s in enumerate(order):
        f[s] = fcol[k]
    return f
