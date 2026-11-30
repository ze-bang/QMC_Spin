"""numpy views of the C++ lattice layer."""
import numpy as np

from . import Cluster


def arrays(cl: Cluster, shell: int = 1) -> dict:
    """pos (N,3), sub (N,), bonds (Nb,2), disp (Nb,3), and for the pyrochlore tets (N/2,4)."""
    ij, d = cl.bonds(shell)
    out = {"pos": np.asarray(cl.pos), "sub": np.asarray(cl.sub), "bonds": np.asarray(ij, dtype=np.int64).reshape(-1, 2),
           "disp": np.asarray(d).reshape(-1, 3)}
    if cl.lattice == "pyrochlore":
        out["tets"] = np.asarray(cl.tets)
    return out


def loop_counts(cl: Cluster, max_len: int = 10) -> dict:
    """Contractible loops by class and winding cycles by length."""
    names = {0: "hexagon", 1: "eight", 2: "ten_site_sharing", 3: "ten_chain", -1: "other"}
    c = {v: 0 for v in names.values()}
    win = {}
    for lp in cl.loops(max_len):
        if lp.winding:
            win[str(len(lp.sites))] = win.get(str(len(lp.sites)), 0) + 1
        else:
            c[names[lp.type]] += 1
    c["winding_by_length"] = dict(sorted(win.items(), key=lambda kv: int(kv[0])))
    return c


def translations(cl: Cluster) -> list:
    """The cluster's translation group as site permutations, one per cell (identity first): perm[i] is the site that
    site i moves to under the translation that takes cell 0 to cell k. Pass it to QED_Spin as
    qed.Symmetry(spatial=translations(cl)[1:]) so its ED splits by momentum without pynauty."""
    nb = cl.n // cl.ncell
    out = []
    for ck in cl.cell:
        a = [x - y for x, y in zip(ck, cl.cell[0])]
        out.append([cl.site([c + d for c, d in zip(cl.cell[i // nb], a)], cl.sub[i]) for i in range(cl.n)])
    return out
