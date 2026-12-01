"""
Computes a partial compressed row storage (CSR) transformation
for a given sparse matrix. Adapted from the code written by
David Gleich. Only returns the index arrays and ignores the
values. Syntax:

    row_ptr, col_idx = sparse2csr(A)

Parameters:

    A - a scipy sparse logical matrix to be converted
        into the CSR format

Outputs:

    row_ptr - row pointer array of the CSR format, 1-based

    col_idx - column index array of the CSR format, 1-based

Translated from sparse2csr.m

MATLAB implementation author(s):

    dgleich@purdue.edu
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=sparse2csr.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def sparse2csr(A: sps.spmatrix) -> tuple[np.ndarray, np.ndarray]:
    """Extracts CSR index arrays from a sparse logical matrix.

    Returns 1-based row_ptr and col_idx arrays, the format that
    downstream functions expect.

    Parameters
    ----------
    A : scipy sparse matrix
        A sparse boolean/logical matrix.

    Returns
    -------
    row_ptr : ndarray of int
        Row pointer array (1-based), length = nrows + 1.
    col_idx : ndarray of int
        Column index array (1-based), length = nnz.
    """

    # Check consistency
    _grumble(A)

    # Convert to CSR format (scipy native) on a copy, since the next two calls work in place
    A_csr = sps.csr_matrix(A, copy=True)

    # Keep only the true entries, in ascending column order within each row
    A_csr.eliminate_zeros()
    A_csr.sort_indices()

    # Extract index arrays and convert to 1-based indexing
    row_ptr = np.array(A_csr.indptr, dtype=int) + 1
    col_idx = np.array(A_csr.indices, dtype=int) + 1

    return row_ptr, col_idx


def _grumble(A: sps.spmatrix) -> None:
    """Input validation for sparse2csr."""

    if not sps.issparse(A):
        raise ValueError('A must be a sparse logical matrix.')
    if A.ndim != 2:
        raise ValueError('A must be a sparse logical matrix.')
    # Check that matrix is logical (boolean) by verifying dtype
    if A.dtype != bool:
        raise ValueError('A must be a sparse logical matrix.')
