"""
Zeroes the specified rows and columns of a matrix. Syntax:

    M = killcross(M, f1idx, f2idx)

Parameters:

    M      - a matrix (dense or sparse)

    f1idx  - indices of the columns that should be zeroed
             (0-based)

    f2idx  - indices of the rows that should be zeroed
             (0-based)

Outputs:

    M      - a matrix with the specified rows and columns
             zeroed

Translated from killcross.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=killcross.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def killcross(
    M: np.ndarray | sps.spmatrix, f1idx: list | np.ndarray, f2idx: list | np.ndarray
) -> np.ndarray | sps.spmatrix:
    """Zeroes specified rows and columns of a matrix.

    Parameters
    ----------
    M : np.ndarray or sparse matrix
        Input matrix.
    f1idx : list or np.ndarray
        Column indices to zero (0-based).
    f2idx : list or np.ndarray
        Row indices to zero (0-based).

    Returns
    -------
    np.ndarray or sparse matrix
        Matrix with specified rows and columns zeroed.
    """

    # Check consistency
    _grumble(M, f1idx, f2idx)

    # Flatten the index arrays, so that a row or a column of indices selects as a vector
    f1idx = np.atleast_1d(np.asarray(f1idx, dtype=int)).ravel()
    f2idx = np.atleast_1d(np.asarray(f2idx, dtype=int)).ravel()

    # Wipe the indices
    if sps.issparse(M):
        # Convert to lil_matrix for efficient row/col zeroing
        M = M.tolil()
        for r in f2idx:
            M[r, :] = 0
        for c in f1idx:
            M[:, c] = 0
        M = M.tocsc()
    else:
        M = np.array(M, copy=True)
        M[f2idx, :] = 0
        M[:, f1idx] = 0

    return M


def _grumble(M: np.ndarray | sps.spmatrix, f1idx: list | np.ndarray, f2idx: list | np.ndarray) -> None:
    """Consistency enforcement for killcross inputs."""
    if not (isinstance(M, np.ndarray) or sps.issparse(M)):
        raise ValueError('M must be a matrix.')
    if isinstance(M, np.ndarray) and M.ndim != 2:
        raise ValueError('M must be a matrix.')

    f1 = np.atleast_1d(np.asarray(f1idx))
    f2 = np.atleast_1d(np.asarray(f2idx))

    if (
        not np.issubdtype(f1.dtype, np.number)
        or not np.issubdtype(f2.dtype, np.number)
        or not np.all(np.isreal(f1))
        or not np.all(np.isreal(f2))
        or np.any(f1 < 0)
        or np.any(f2 < 0)
        or np.any(f1 != np.floor(f1))
        or np.any(f2 != np.floor(f2))
    ):
        raise ValueError('index arrays must contain non-negative integers.')

    # An index array equals its unique() only if it is a sorted, duplicate-free row or column, which a 0x0 [] is not
    for index_array in (f1, f2):
        if (index_array.ndim == 2 and 1 not in index_array.shape) or index_array.ndim > 2 or index_array.shape == (0,):
            raise ValueError('repeated elements not allowed in the index arrays.')
        if not np.array_equal(index_array.ravel(), np.unique(index_array)):
            raise ValueError('repeated elements not allowed in the index arrays.')

    shape = M.shape
    if np.any(f1 >= shape[1]) or np.any(f2 >= shape[0]):
        raise ValueError('index array element exceeds spectrum matrix dimension.')
