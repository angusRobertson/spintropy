"""
Transfer matrix calculation for linear filters. Syntax:

    T = transfermat(amp_inps, amp_outs)

Parameters:

    amp_inps - a matrix with amplifier input vectors as columns

    amp_outs - a matrix with amplifier output vectors as columns

Outputs:

    T        - the transfer matrix, such that amp_outs = T @ amp_inps
               in the least squares sense

Note: the number of input-output vector pairs should be bigger than
the number of elements in those vectors.

Translated from transfermat.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=transfermat.m

"""

from __future__ import annotations

import warnings

import numpy as np
import scipy.linalg as sla


def transfermat(amp_inps: np.ndarray, amp_outs: np.ndarray) -> np.ndarray:
    """
    Compute the transfer matrix T such that amp_outs = T @ amp_inps
    in the least squares sense.

    Parameters
    ----------
    amp_inps : numpy.ndarray
        Matrix with amplifier input vectors as columns, shape (n, m)
        where m >= n.

    amp_outs : numpy.ndarray
        Matrix with amplifier output vectors as columns, shape (n, m)
        where m >= n.

    Returns
    -------
    T : numpy.ndarray
        Transfer matrix, shape (n, n).
    """

    # Check consistency
    _grumble(amp_inps, amp_outs)

    # Solve T @ amp_inps = amp_outs as its conjugate transposed system
    T = _mldivide(amp_inps.conj().T, amp_outs.conj().T).conj().T

    return T


def _mldivide(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """MATLAB's backslash for a matrix and a stack of right-hand sides.

    A square matrix goes through LU, whose zero pivot gives Inf or NaN. A
    rectangular one goes through QR with column pivoting, solved on the leading
    rank pivot columns with the other entries of the answer exactly zero.

    DIV: cfb6e04270d092736b52f0
    """

    # An empty system has an empty answer
    if A.size == 0:
        return np.zeros((A.shape[1], B.shape[1]), dtype=np.result_type(A, B, float))

    # Square systems have LU, and lu_factor warns about an exact zero pivot
    if A.shape[0] == A.shape[1]:
        return sla.lu_solve(sla.lu_factor(A), B)

    # Rectangular systems have QR with column pivoting
    Q, R, pivot, rank, tolerance = _pivoted_qr(A)

    # Report what MATLAB's warning reports, which it does not give for full row rank
    if rank < min(A.shape):
        warnings.warn(f'Rank deficient, rank = {rank}, tol = {tolerance:e}.', stacklevel=3)

    # Solve on the pivot columns and leave the rest at exactly zero
    X = np.zeros((A.shape[1], B.shape[1]), dtype=np.result_type(A, B, float))
    if rank > 0:
        X[pivot[:rank], :] = sla.solve_triangular(R[:rank, :rank], (Q.conj().T @ B)[:rank, :])

    return X


def _pivoted_qr(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float]:
    """QR with column pivoting, with the rank and the rank tolerance MATLAB R2025b's backslash prints in its warning.

    Returns (Q, R, pivot, rank, tolerance). The tolerance is ten times larger for
    a matrix with a nonzero imaginary part.

    DIV: cfb6e04270d092736b52f0
    """

    # Factorise, and take the tolerance from the largest pivot
    Q, R, pivot = sla.qr(A, mode='economic', pivoting=True)
    tolerance = np.finfo(float).eps * max(A.shape) * float(abs(R[0, 0]))

    # A complex matrix has the larger tolerance, and an imaginary part of all zeros makes a real one
    if np.any(np.imag(A) != 0.0):
        tolerance = 10.0 * tolerance

    # Pivots above the tolerance count towards the rank
    rank = int(np.sum(np.abs(np.diag(R)) > tolerance))

    return Q, R, pivot, rank, tolerance


def _grumble(amp_inps: np.ndarray, amp_outs: np.ndarray) -> None:
    """Consistency enforcement for transfermat inputs."""
    if not isinstance(amp_inps, np.ndarray) or amp_inps.ndim != 2:
        raise ValueError('amp_inps must be a stack of column vectors wider than it is tall.')
    if amp_inps.shape[1] < amp_inps.shape[0]:
        raise ValueError('amp_inps must be a stack of column vectors wider than it is tall.')
    if not isinstance(amp_outs, np.ndarray) or amp_outs.ndim != 2:
        raise ValueError('amp_outs must be a stack of column vectors wider than it is tall.')
    if amp_outs.shape[1] < amp_outs.shape[0]:
        raise ValueError('amp_outs must be a stack of column vectors wider than it is tall.')
    if amp_inps.shape[1] != amp_outs.shape[1]:
        raise ValueError('the number of vectors in amp_inps and amp_outs stacks must be the same.')
