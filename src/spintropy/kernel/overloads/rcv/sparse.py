"""
Converts an RCV sparse matrix into a scipy.sparse matrix. Syntax:

    a = sparse(a)

Parameters:

    a   - RCV sparse matrix

Outputs:

    a   - scipy.sparse matrix, CSC format

Note: an RCV object is a bag of (row, col, val) triplets in which
      duplicate (row, col) pairs are legal. This is the one place
      where those duplicates are summed, which is what lets plus()
      and the two concatenations be pure array appends.

Note: numerically zero entries are dropped, which scipy would
      otherwise store, so that nnz counts only non-zero values.

Translated from @rcv/sparse.m

MATLAB implementation author(s):

    m.keitel@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rcv/sparse.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy.kernel.overloads.rcv.rcv import Rcv


def sparse(a: Rcv) -> sps.csc_matrix:
    """Convert an RCV sparse matrix into a scipy.sparse matrix.

    Parameters
    ----------
    a : Rcv
        An RCV sparse matrix.

    Returns
    -------
    sps.csc_matrix
        The matrix represented by a, in CSC format, with duplicate
        (row, col) pairs summed and numerically zero entries dropped.
        The argument is not modified.
    """

    # Check consistency
    _grumble(a)

    # Check if empty
    if a.col.size == 0:
        # Empty matrix of a specified size
        # DIV: 9d3b52f5616082635a0e30
        a_sparse = sps.csc_matrix((a.num_rows, a.num_cols), dtype=np.float64)

    else:
        # Call the scipy sparse matrix constructor
        # DIV: f2a2ae5d1197bb10f89d21
        # KEEP: dbf723513ca0851dca4774
        a_sparse = sps.coo_matrix((a.val, (a.row, a.col)), shape=(a.num_rows, a.num_cols)).tocsc()

        # Drop the numerically zero entries, which scipy would otherwise store
        # DIV: 3fff7f773756e54d1b95d7
        a_sparse.eliminate_zeros()

    return a_sparse


def _grumble(a: Rcv) -> None:
    """Consistency enforcement for sparse.

    Parameters
    ----------
    a : Rcv
        Must be an RCV sparse matrix.
    """

    # The input must be an RCV sparse matrix
    if not isinstance(a, Rcv):
        raise ValueError('the input must be an RCV sparse matrix.')
