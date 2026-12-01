"""
Removes from the Hermitian operator A the part that does not com-
mute with the Hermitian operator B. Syntax:

    C = remncomm(A, EvecB, EvalB)

Parameters:

    A     -  a square matrix

    EvecB -  a square matrix containing eigenvectors
             of B in columns

    EvalB -  a column vector containing the eigenvalues
             of B in the same order as the columns of EvecB

Outputs:

    C     -  a square matrix

Note: within a degenerate eigenspace of B, every Hermitian operator
      supported on that eigenspace commutes with B, so the corres-
      ponding block of A (not just its diagonal) is kept

Translated from remncomm.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=remncomm.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def remncomm(
    A: np.ndarray | sps.spmatrix, EvecB: np.ndarray | sps.spmatrix, EvalB: np.ndarray
) -> np.ndarray | sps.spmatrix:
    """Removes from A the part that does not commute with B,
    given the eigenvectors and the eigenvalues of B.

    Parameters
    ----------
    A : numpy.ndarray or scipy.sparse matrix
        A Hermitian square matrix.
    EvecB : numpy.ndarray or scipy.sparse matrix
        A square matrix containing eigenvectors of B in columns.
    EvalB : numpy.ndarray
        Real floating-point eigenvalues of B, shape (n,), in the
        same order as the columns of EvecB.

    Returns
    -------
    numpy.ndarray or scipy.sparse matrix
        The part of A that commutes with B; sparse only when
        both A and EvecB are sparse.
    """

    # Check consistency
    _grumble(A, EvecB, EvalB)

    # Move A into the eigenbasis of B
    A = EvecB.conj().T @ A @ EvecB

    # Zero out elements linking eigenvalues of B that differ by more than eigensolver roundoff
    # DIV: 1a1fe04af990ed90aa5bc8
    degen_mask = np.abs(EvalB[:, np.newaxis] - EvalB[np.newaxis, :]) <= 100 * EvalB.size * np.spacing(
        np.max(EvalB) - np.min(EvalB)
    )
    # KEEP: 073b9f97cf164842347a9c
    if sps.issparse(A):
        A = A.multiply(degen_mask)
    else:
        A = np.multiply(A, degen_mask)

    # Move the commuting part back into the original basis
    A = EvecB @ A @ EvecB.conj().T

    return A


def _grumble(A: np.ndarray | sps.spmatrix, EvecB: np.ndarray | sps.spmatrix, EvalB: np.ndarray) -> None:
    """Consistency enforcement for remncomm inputs."""

    if not isinstance(A, (np.ndarray, sps.spmatrix)):
        raise ValueError('A must be a Hermitian matrix.')
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError('A must be a Hermitian matrix.')

    # Check that A is exactly Hermitian, keeping a sparse A sparse
    if sps.issparse(A):
        is_hermitian = (A != A.conj().T).nnz == 0
    else:
        is_hermitian = np.array_equal(A, A.conj().T)
    if not is_hermitian:
        raise ValueError('A must be a Hermitian matrix.')

    if not isinstance(EvecB, (np.ndarray, sps.spmatrix)):
        raise ValueError('EvecB must be a square array of column vectors.')
    if EvecB.ndim != 2 or EvecB.shape[0] != EvecB.shape[1]:
        raise ValueError('EvecB must be a square array of column vectors.')

    # DIV: b3fa71b25c23295d346423
    if (
        not isinstance(EvalB, np.ndarray)
        or not np.issubdtype(EvalB.dtype, np.floating)
        or EvalB.ndim != 1
        or not np.all(np.isfinite(EvalB))
        or EvalB.size != EvecB.shape[1]
    ):
        raise ValueError(
            'EvalB must be a finite real floating-point column vector with as many elements as EvecB has columns.'
        )

    # DIV: b4eb0b9ec32583ea06b155
    with np.errstate(over='ignore'):
        spread = np.max(EvalB) - np.min(EvalB)
    if not np.isfinite(spread):
        raise ValueError('the spread of EvalB must be representable in floating point.')
