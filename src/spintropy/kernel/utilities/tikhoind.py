"""
Analytical Tikhonov regularised solution to K*x=y without any
constraints (sign-indefinite output). Syntax:

    x, err, reg = tikhoind(K, D, y, lam, compute_err=True, compute_reg=True)

Parameters:

    K           - kernel matrix, may be complex, may be non-square

    D           - regularisation matrix

    y           - a column vector, may be complex

    lam         - Tikhonov regularisation parameter

    compute_err - keyword, whether to compute the error signal,
                  True by default

    compute_reg - keyword, whether to compute the regularisation
                  signal, True by default

Outputs:

    x      - a real vector, a minimum of
             norm(K*x-y, 2)**2 + lam*norm(D*x, 2)**2

    err    - error signal norm(K*x-y, 2)**2, None when
             compute_err is False

    reg    - regularisation signal norm(D*x, 2)**2, None when
             compute_reg is False

Note: for best numerical performance, scale K to have approxima-
      tely unit 2-norm, and y to have approximately unit 1-norm.

Note: see tikhonov.py for the positive-constrained solver.

Translated from tikhoind.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=tikhoind.m

"""

from __future__ import annotations

import numpy as np


def tikhoind(
    K: np.ndarray,
    D: np.ndarray,
    y: np.ndarray,
    lam: int | float | np.integer | np.floating,
    *,
    compute_err: bool = True,
    compute_reg: bool = True,
) -> tuple[np.ndarray, float | None, float | None]:
    """Computes Tikhonov-regularised solution to K*x = y (unconstrained).

    Parameters
    ----------
    K : ndarray
        Kernel matrix, may be complex and/or non-square.
    D : ndarray
        Regularisation matrix.
    y : ndarray
        Right-hand side column vector, may be complex.
    lam : float
        Tikhonov regularisation parameter (non-negative real).
    compute_err : bool
        Whether to compute the error signal.
    compute_reg : bool
        Whether to compute the regularisation signal.

    Returns
    -------
    x : ndarray
        Solution vector.
    err : float or None
        Error signal norm(K*x - y, 2)**2, None when compute_err is False.
    reg : float or None
        Regularisation signal norm(D*x, 2)**2, None when compute_reg is False.
    """

    # Check consistency
    _grumble(K, D, y, lam, compute_err, compute_reg)

    # Convert to arrays
    K = np.asarray(K)
    D = np.asarray(D)
    y = np.asarray(y)

    # Analytical solution: x = (K'*K + lam*D'*D) \ (K'*y)
    KtK = K.conj().T @ K
    DtD = D.conj().T @ D
    Kty = K.conj().T @ y
    x = np.linalg.solve(KtK + lam * DtD, Kty)

    # Error signal, if required
    err = np.linalg.norm(K @ x - y, 2) ** 2 if compute_err else None

    # Regularisation signal, if required
    reg = np.linalg.norm(D @ x, 2) ** 2 if compute_reg else None

    return x, err, reg


def _grumble(
    K: np.ndarray,
    D: np.ndarray,
    y: np.ndarray,
    lam: int | float | np.integer | np.floating,
    compute_err: bool,
    compute_reg: bool,
) -> None:
    """Input validation for tikhoind."""

    K = np.asarray(K)
    D = np.asarray(D)
    y = np.asarray(y)

    if (
        not np.issubdtype(K.dtype, np.number)
        or not np.issubdtype(D.dtype, np.number)
        or not np.issubdtype(y.dtype, np.number)
    ):
        raise ValueError('all inputs must be numeric.')

    if not isinstance(lam, (int, float, np.integer, np.floating)):
        raise ValueError('all inputs must be numeric.')

    if K.shape[0] != y.shape[0]:
        raise ValueError('dimensions of K and y are not consistent.')

    if not np.isreal(lam) or not np.isscalar(lam) or lam < 0:
        raise ValueError('lam must be a positive real scalar.')

    if not isinstance(compute_err, bool) or not isinstance(compute_reg, bool):
        raise ValueError('compute_err and compute_reg must be True or False.')
