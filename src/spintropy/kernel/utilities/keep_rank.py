"""
Truncates the singular value decomposition at the specified rank
and reassembles the matrix. Syntax:

    A = keep_rank(A, nsvk)

Parameters:

    A     - real or complex matrix, will be converted to
            dense if a sparse matrix is received

    nsvk  - number of singular values to keep

Outputs:

    A     - filtered matrix, returned as dense

Translated from keep_rank.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=keep_rank.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def keep_rank(A: np.ndarray | sps.spmatrix, nsvk: int) -> np.ndarray:
    """Truncates SVD at the specified rank and rebuilds the matrix.

    Parameters
    ----------
    A : np.ndarray or sparse matrix
        Real or complex matrix.
    nsvk : int
        Number of singular values to keep.

    Returns
    -------
    np.ndarray
        The rank-truncated matrix (dense).
    """

    # Check consistency
    _grumble(A, nsvk)

    # Convert sparse to dense
    if sps.issparse(A):
        A = A.toarray()
    else:
        A = np.asarray(A, dtype=complex if np.iscomplexobj(A) else float)

    # Run singular value decomposition
    U, S, Vh = np.linalg.svd(A, full_matrices=True)

    # Truncate to the specified rank and rebuild
    A = U[:, :nsvk] @ np.diag(S[:nsvk]) @ Vh[:nsvk, :]

    return A


def _grumble(A: np.ndarray | sps.spmatrix, nsvk: int) -> None:
    """Consistency enforcement for keep_rank inputs."""
    if sps.issparse(A):
        shape = A.shape
    else:
        A_arr = np.asarray(A)
        if not np.issubdtype(A_arr.dtype, np.number):
            raise ValueError('A must be a matrix.')
        shape = A_arr.shape
    if len(shape) != 2 or shape[0] <= 1 or shape[1] <= 1:
        raise ValueError('A must be a matrix.')
    nsvk_val = int(nsvk)
    if (
        not isinstance(nsvk, (int, float, np.integer, np.floating))
        or not np.isreal(nsvk)
        or nsvk_val < 1
        or nsvk != nsvk_val
        or nsvk_val > shape[0]
        or nsvk_val > shape[1]
    ):
        raise ValueError('nsvk must be a positive integer smaller than dim(A).')
