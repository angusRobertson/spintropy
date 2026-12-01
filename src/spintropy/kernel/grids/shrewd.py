"""
Computes SHREWD weights for a given two- or three-angle spherical
grid. See the paper by Eden and Levitt for details on how the al-
gorithm works: http://dx.doi.org/10.1006/jmre.1998.1427 Syntax:

     weights = shrewd(alphas, betas, gammas, max_rank, max_error)

Parameters:

     alphas - alpha Euler angles (ZYZ active) of the
              grid, in radians, set to all-zeros for
              two-angle grids

      betas - beta Euler angles (ZYZ active) of the
              grid, in radians

     gammas - gamma Euler angles (ZYZ active) of the
              grid, in radians

   max_rank - maximum spherical rank to take into consi-
              deration when minimizing residuals

  max_error - maximum residual absolute error per spheri-
              cal function

Outputs:

    weights - a vector of grid weights for each
              [alpha beta gamma] point supplied.

Translated from shrewd.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=shrewd.m

"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla

from spintropy import add_citation, wigner, lm2lin, lmn2lin


@add_citation('Eden1998', 'Gaussian spherical quadrature powder averaging')
def shrewd(
    alphas: np.ndarray,
    betas: np.ndarray,
    gammas: np.ndarray,
    max_rank: int,
    max_error: int | float | np.integer | np.floating,
) -> np.ndarray:
    """Computes SHREWD weights for a spherical grid.

    Parameters
    ----------
    alphas : numpy.ndarray
        (n,) array of alpha Euler angles (radians).

    betas : numpy.ndarray
        (n,) array of beta Euler angles (radians).

    gammas : numpy.ndarray
        (n,) array of gamma Euler angles (radians).

    max_rank : int
        Maximum spherical rank to consider.

    max_error : float
        Maximum residual absolute error per spherical function.

    Returns
    -------
    weights : numpy.ndarray
        (n,) array of grid weights.
    """

    # Check consistency
    _grumble(alphas, betas, gammas, max_rank, max_error)

    # The grumble admits a whole-number float, but array extents and ranges need an integer
    max_rank = int(max_rank)

    # A list of angles is the same vector as an array of them
    alphas = np.asarray(alphas)
    betas = np.asarray(betas)
    gammas = np.asarray(gammas)

    # Decide the grid type
    if np.all(alphas == 0):
        # Number of rows in the spherical harmonic matrix
        n_rows = lm2lin(max_rank, -max_rank) + 1

        # Preallocate spherical harmonic matrix
        H = np.zeros((n_rows, len(alphas)), dtype=complex)

        # Fill spherical harmonic matrix
        for k in range(len(alphas)):
            for l in range(max_rank + 1):
                D = wigner(l, alphas[k], betas[k], gammas[k])
                for m in range(l, -l - 1, -1):
                    H[lm2lin(l, m), k] = D[l, l + m]

        # Get the right hand side vector
        v = max_error * np.ones(n_rows)
        v[0] = 1.0 - max_error

    else:
        # Number of rows in the Wigner function matrix
        n_rows = lmn2lin(max_rank, -max_rank, -max_rank) + 1

        # Preallocate Wigner function matrix
        H = np.zeros((n_rows, len(alphas)), dtype=complex)

        # Fill Wigner function matrix
        for k in range(len(alphas)):
            for l in range(max_rank + 1):
                D = wigner(l, alphas[k], betas[k], gammas[k])
                for m in range(l, -l - 1, -1):
                    for n_proj in range(l, -l - 1, -1):
                        H[lmn2lin(l, m, n_proj), k] = D[l + m, l + n_proj]

        # Get the right hand side vector
        v = max_error * np.ones(n_rows)
        v[0] = 1.0 - max_error

    # Compute the weights
    weights = np.real(_mldivide(H, v))
    weights = weights / np.sum(weights)

    # Run some diagnostics
    if np.any(weights == 0):
        raise ValueError('zero weights detected - increase the maximum rank.')
    if np.any(weights < 0):
        raise ValueError('negative weights detected - reduce the accuracy threshold.')

    return weights


def _mldivide(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """MATLAB's mldivide for a rectangular system: the BASIC solution.

    QR with column pivoting, solved on the leading `rank` pivot columns with
    the remaining entries left at exactly zero. Those zeros are the point.
    KEEP: c1b7a4d0e59f38625ba4c7
    """
    # Pivoted QR, and the numerical rank from the diagonal of R
    A = np.asarray(A)
    b = np.asarray(b, dtype=A.dtype)
    Q, R, pivot = sla.qr(A, mode='economic', pivoting=True)
    tolerance = np.finfo(float).eps * max(A.shape) * abs(R[0, 0])
    rank = int(np.sum(np.abs(np.diag(R)) > tolerance))

    # Solve on the leading pivot columns, leaving the other entries at zero
    x = np.zeros(A.shape[1], dtype=A.dtype)
    x[pivot[:rank]] = sla.solve_triangular(R[:rank, :rank], (Q.conj().T @ b)[:rank])
    return x


def _grumble(
    alphas: np.ndarray,
    betas: np.ndarray,
    gammas: np.ndarray,
    max_rank: int,
    max_error: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for shrewd."""
    alphas = np.asarray(alphas)
    betas = np.asarray(betas)
    gammas = np.asarray(gammas)

    if not np.isreal(alphas).all() or not np.all(np.isfinite(alphas)) or alphas.ndim != 1:
        raise ValueError('alphas must be a 1D array of real numbers.')
    if not np.isreal(betas).all() or not np.all(np.isfinite(betas)) or betas.ndim != 1:
        raise ValueError('betas must be a 1D array of real numbers.')
    if not np.isreal(gammas).all() or not np.all(np.isfinite(gammas)) or gammas.ndim != 1:
        raise ValueError('gammas must be a 1D array of real numbers.')
    if alphas.size != betas.size:
        raise ValueError('the number of elements in alphas and betas must be the same.')
    if betas.size != gammas.size:
        raise ValueError('the number of elements in betas and gammas must be the same.')
    if (
        not isinstance(max_rank, (int, float, np.integer, np.floating))
        or not np.isreal(max_rank)
        or not np.isfinite(max_rank)
        or max_rank < 1
        or max_rank != int(max_rank)
    ):
        raise ValueError('max_rank must be a positive real integer.')
    if (
        not isinstance(max_error, (int, float, np.integer, np.floating))
        or not np.isreal(max_error)
        or not np.isfinite(max_error)
        or max_error < 0
    ):
        raise ValueError('max_error must be a non-negative real number.')
