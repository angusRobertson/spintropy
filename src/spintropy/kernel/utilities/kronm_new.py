"""
Calculates (Q[0] (x) Q[1] (x) ... (x) Q[n-1]) * M without opening
Kronecker products. Syntax:

    M = kronm_new(Q, M)

Parameters:

    Q - list of Kronecker factor matrices

    M - a vector or a matrix of appropriate dimension

Output:

    M - a vector or a matrix of appropriate dimension

Translated from kronm_new.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=kronm.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def kronm_new(Q: list, M: np.ndarray | sps.spmatrix) -> np.ndarray:
    """Applies a Kronecker product of matrices to M without
    forming the full Kronecker product.

    Parameters
    ----------
    Q : list
        List of matrices (dense or sparse) representing the
        Kronecker factors.
    M : np.ndarray
        A vector or matrix of appropriate dimension.

    Returns
    -------
    np.ndarray
        The result of (Q[0] (x) Q[1] (x) ... (x) Q[-1]) @ M.
    """

    # Check consistency
    _grumble(Q, M)

    # Dimension statistics
    n_mats_in_q = len(Q)
    if sps.issparse(M):
        M = M.toarray()
    M = np.asarray(M, dtype=complex if np.iscomplexobj(M) else float)
    n_cols_in_m = M.shape[1] if M.ndim == 2 else 1
    if M.ndim == 1:
        M = M.reshape(-1, 1)

    # Row and column counts in Q, in reverse order
    row_dims = np.zeros(n_mats_in_q, dtype=int)
    col_dims = np.zeros(n_mats_in_q, dtype=int)
    for n in range(n_mats_in_q):
        q_mat = Q[n_mats_in_q - n - 1]
        if sps.issparse(q_mat):
            row_dims[n], col_dims[n] = q_mat.shape
        else:
            row_dims[n], col_dims[n] = np.asarray(q_mat).shape

    # Fold up implicit dimensions of M
    new_shape = list(col_dims) + [n_cols_in_m]
    M = M.reshape(new_shape, order='F')

    # Run the products
    for n in range(n_mats_in_q):
        # Get the n-th Q matrix as a dense array
        q_mat = Q[n]
        if sps.issparse(q_mat):
            q_mat = q_mat.toarray()
        q_mat = np.asarray(q_mat)

        # Contract each implicit dimension: axis 1 of the Q matrix against axis
        # n_mats_in_q - 1 of M, its last spatial axis after the previous contractions
        M = np.tensordot(q_mat, M, axes=([1], [n_mats_in_q - 1]))

    # Unfold implicit dimensions of M
    M = M.reshape(int(np.prod(row_dims)), n_cols_in_m, order='F')

    return M


def _grumble(Q: list, M: np.ndarray | sps.spmatrix) -> None:
    """Consistency enforcement for kronm_new inputs."""
    if not isinstance(Q, (list, tuple)):
        raise ValueError('Q must be a list.')
    for n in range(len(Q)):
        q = Q[n]
        if sps.issparse(q):
            if q.ndim != 2:
                raise ValueError('Q must be a list of matrices.')
        elif isinstance(q, np.ndarray):
            if q.ndim != 2:
                raise ValueError('Q must be a list of matrices.')
        else:
            q_arr = np.asarray(q)
            if q_arr.ndim != 2:
                raise ValueError('Q must be a list of matrices.')
    if not (isinstance(M, np.ndarray) or sps.issparse(M) or np.issubdtype(np.asarray(M).dtype, np.number)):
        raise ValueError('M must be numeric.')
