"""Small exact diagonalization of the library's own Model object: sparse H in a basis of S^z states."""
import itertools

import numpy as np
import scipy.sparse as sp


def basis(n: int, n_up=None) -> np.ndarray:
    """Sorted uint64 states: all 2^n, or those with n_up up spins."""
    if n_up is None:
        return np.arange(1 << n, dtype=np.uint64)
    return np.array(sorted(sum(1 << i for i in c) for c in itertools.combinations(range(n), n_up)), dtype=np.uint64)


def sparse_h(model, states: np.ndarray) -> sp.csr_matrix:
    diag, r, c, v, leak = model.matrix_elements(states)
    n = len(states)
    return (sp.csr_matrix((v, (r, c)), shape=(n, n)) + sp.diags(diag)).tocsr()
