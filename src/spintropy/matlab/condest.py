"""
1-norm condition number estimate, MATLAB style. Syntax:

    c = condest(A)

Parameters:

    A - a square matrix, dense or scipy sparse

Outputs:

    c - a lower bound on cond(A,1) = norm(A,1)*norm(inv(A),1),
        Inf when A is exactly singular, and 0 when A is empty

There is no condest.m in Spinach: condest is MATLAB's own function. The
experiments dnp_field_scan and dnp_freq_scan refuse a run on its result,
and there is no NumPy or SciPy function that spells the same thing.

The estimate is Higham and Tisseur's block 1-norm estimator, which is
the algorithm MATLAB's condest documents and the one that
scipy.sparse.linalg.onenormest implements. norm(A,1) is computed
exactly, as the largest absolute column sum; only norm(inv(A),1) is
estimated, through an LU factorisation.

Being an estimator, it returns a LOWER bound: the true condition
number can be larger. That is the direction that matters for a guard
which refuses when the estimate is too HIGH, since a refusal is never
spurious.

From 5x5 up it is also RANDOMISED, as MATLAB's condest is. onenormest
draws its starting matrix from the legacy global np.random stream, so
two readings of the same matrix can differ, and a caller whose threshold
sits near the estimate will see the decision move between runs.

Up to 4x4 MATLAB is exact and repeatable, and so is this: norm(inv(A),1)
is then the largest absolute column sum of the inverse itself.

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://www.mathworks.com/help/matlab/ref/condest.html

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla


def condest(A: np.ndarray | sps.spmatrix) -> float:
    """Lower bound on the 1-norm condition number of a square matrix.

    Parameters
    ----------
    A : ndarray or scipy sparse matrix
        The matrix to estimate. Must be square.

    Returns
    -------
    float
        An estimate of ``norm(A,1) * norm(inv(A),1)``, ``inf`` when
        *A* is exactly singular or has a zero column, and ``0.0`` when
        *A* is empty.
    """

    # Check consistency
    _grumble(A)

    # One factorisation path, so a dense argument is converted
    A_sparse = sps.csc_matrix(A)

    # MATLAB answers zero for an empty matrix, before anything is factorised
    if A_sparse.shape[0] == 0:
        return 0.0

    # Largest absolute column sum, computed rather than estimated
    norm_a = float(np.abs(A_sparse).sum(axis=0).max())
    if norm_a == 0.0:
        return np.inf

    # MATLAB returns Inf for a singular argument rather than raising
    try:
        lu = spla.splu(A_sparse)
    except RuntimeError:
        return np.inf

    # An exactly singular factor reaches here as a zero pivot
    diag_u = lu.U.diagonal()
    if diag_u.size == 0 or np.any(diag_u == 0):
        return np.inf

    # norm(inv(A),1), exact for a matrix this small
    shape = A_sparse.shape
    dtype = A_sparse.dtype
    if shape[0] <= 4:
        return norm_a * float(np.abs(lu.solve(np.eye(shape[0], dtype=dtype))).sum(axis=0).max())

    # norm(inv(A),1), estimated without ever forming inv(A)
    inverse = spla.LinearOperator(
        shape,
        matvec=lambda b: lu.solve(np.asarray(b, dtype=dtype)),
        rmatvec=lambda b: lu.solve(np.asarray(b, dtype=dtype), trans='H'),
        dtype=dtype,
    )
    norm_inv = float(spla.onenormest(inverse))

    return norm_a * norm_inv


def _grumble(A: np.ndarray | sps.spmatrix) -> None:
    """Input validation for condest.

    Parameters
    ----------
    A : ndarray or scipy sparse matrix
        Must be a square matrix.
    """

    # The argument must be a matrix we can factorise
    if not (isinstance(A, np.ndarray) or sps.issparse(A)):
        raise ValueError('A must be a matrix.')
    if len(A.shape) != 2 or A.shape[0] != A.shape[1]:
        raise ValueError('A must be a square matrix.')
