"""
Strongly connected components of a graph.

David Gleich's implementation of Tarjan's algorithm:

    http://dx.doi.org/10.1137/0201010

Syntax:

    sci = scomponents(A)

Parameters:

    A   - a logical square matrix (dense ndarray or scipy sparse)
          with True/1 for connected nodes in the graph

Outputs:

    sci - a 1D numpy array of integers specifying the strongly
          connected component that each node belongs to. Component
          labels start at 1.

Translated from scomponents.m

MATLAB implementation author(s):

    dgleich@purdue.edu
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=scomponents.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from spintropy import add_citation


@add_citation('Tarjan1972', 'Strongly connected components algorithm')
def scomponents(A: np.ndarray | sps.spmatrix) -> np.ndarray:
    """Find strongly connected components using Tarjan's algorithm.

    Parameters
    ----------
    A : ndarray or scipy sparse matrix
        Square logical/boolean adjacency matrix.

    Returns
    -------
    numpy.ndarray
        Integer array of component labels (1-based) for each node.
    """

    # Check consistency
    _grumble(A)

    # Convert to CSR format for efficient row access, on a copy since the next call works in place
    A_csr = sps.csr_matrix(A, copy=True)

    # Keep only the true entries, since a stored False is not an edge of the graph
    A_csr.eliminate_zeros()

    # Get the CSR index arrays
    rp = A_csr.indptr
    ci = A_csr.indices

    # Run Tarjan's algorithm
    n = len(rp) - 1
    sci = np.zeros(n, dtype=int)
    cn = 1
    root = np.zeros(n, dtype=int)
    dt = np.zeros(n, dtype=int)
    t = 0
    cs = np.zeros(n, dtype=int)
    css = 0
    rs = np.zeros(2 * n, dtype=int)
    rss = 0

    for sv in range(n):
        v = sv
        if root[v] > 0:
            continue

        # Push onto recursion stack
        rss += 1
        rs[2 * rss - 2] = v
        rs[2 * rss - 1] = rp[v]
        root[v] = v + 1
        sci[v] = -1
        dt[v] = t
        t += 1
        css += 1
        cs[css - 1] = v

        while rss > 0:
            v = rs[2 * rss - 2]
            ri = rs[2 * rss - 1]
            rss -= 1

            while ri < rp[v + 1]:
                w = ci[ri]
                ri += 1
                if root[w] == 0:
                    root[w] = w + 1
                    sci[w] = -1
                    dt[w] = t
                    t += 1
                    css += 1
                    cs[css - 1] = w
                    rss += 1
                    rs[2 * rss - 2] = v
                    rs[2 * rss - 1] = ri
                    v = w
                    ri = rp[w]
                    continue

            for ri in range(rp[v], rp[v + 1]):
                w = ci[ri]
                if sci[w] == -1:
                    if dt[root[v] - 1] > dt[root[w] - 1]:
                        root[v] = root[w]

            if root[v] == v + 1:
                while css > 0:
                    w = cs[css - 1]
                    css -= 1
                    sci[w] = cn
                    if w == v:
                        break
                cn += 1

    return sci


def _grumble(A: np.ndarray | sps.spmatrix) -> None:
    """Input validation for scomponents.

    Parameters
    ----------
    A : ndarray or scipy sparse matrix
        Must be a square logical matrix.
    """

    # Check type
    if sps.issparse(A):
        nrows, ncols = A.shape
    elif isinstance(A, np.ndarray):
        if A.ndim != 2:
            raise ValueError('the input must be a square logical matrix.')
        nrows, ncols = A.shape
    else:
        raise ValueError('the input must be a square logical matrix.')

    # Check square
    if nrows != ncols:
        raise ValueError('the input must be a square logical matrix.')
