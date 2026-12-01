"""
Returns True for unit matrices. The test is designed to be
computationally affordable. Syntax:

    verdict = iseye(m)

Parameters:

    m        - a matrix

Outputs:

    verdict  - True or False

Translated from iseye.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=iseye.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def iseye(m: np.ndarray | sps.spmatrix) -> bool:
    """Returns True for unit (identity) matrices.

    The test is designed to be computationally affordable. It
    checks that the matrix is square, diagonal, and then uses
    a random test vector to verify that M*a == a for a random
    vector a.

    Parameters
    ----------
    m : np.ndarray or scipy.sparse matrix
        A numeric matrix (dense or sparse).

    Returns
    -------
    bool
        True if the matrix is an identity matrix, False otherwise.
    """

    # Check consistency
    _grumble(m)

    # Get matrix dimensions
    nrows, ncols = m.shape

    # Check if the matrix is square
    if nrows != ncols:
        # Not even square
        verdict = False

    elif not _isdiag(m):
        # Not even diagonal
        verdict = False

    else:
        # Test vector
        a = np.random.randn(ncols, 1)

        # Compare with unit
        residual = m @ a - a
        if np.count_nonzero(residual) != 0:
            # Test failed
            verdict = False

        else:
            # Actually unit
            verdict = True

    return verdict


def _isdiag(m: np.ndarray | sps.spmatrix) -> bool:
    """Check if a matrix is diagonal.

    Parameters
    ----------
    m : np.ndarray or scipy.sparse matrix
        A numeric matrix (dense or sparse).

    Returns
    -------
    bool
        True if the matrix is diagonal, False otherwise.
    """

    if sps.issparse(m):
        # Convert to COO format for efficient structural inspection
        coo = sps.coo_matrix(m)

        # Check that all stored entries that are not zero are on the diagonal
        if coo.nnz == 0:
            return True
        not_zero = coo.data != 0
        return np.all(coo.row[not_zero] == coo.col[not_zero])

    else:
        # For dense matrices, check off-diagonal elements
        return np.count_nonzero(m - np.diag(np.diag(m))) == 0


def _grumble(m: np.ndarray | sps.spmatrix) -> None:
    """Input validation for iseye.

    Parameters
    ----------
    m : np.ndarray or scipy.sparse matrix
        A numeric matrix.
    """

    # Check that the input is numeric
    if sps.issparse(m):
        if not np.issubdtype(m.dtype, np.number):
            raise ValueError('M must be numeric.')
    elif isinstance(m, np.ndarray):
        if not np.issubdtype(m.dtype, np.number):
            raise ValueError('M must be numeric.')
    else:
        raise ValueError('M must be numeric.')
