"""
Tikhonov regularised solution to K*x=y with a positivity
constraint on x using regularised Newton-Raphson method.
Syntax:

    x, err, reg = tikhonov(K, D, KtK, DtD, H, y, lam)

Parameters:

    K      - kernel matrix, may be complex, may be non-square

    D      - regularisation matrix, leave None to use finite
             difference second derivative matrix

    KtK    - K'*K, for repeated calls it may be faster to pre-
             compute this quantity, leave None otherwise

    DtD    - D'*D, for repeated calls it may be faster to pre-
             compute this quantity, leave None otherwise

    H      - Tikhonov Hessian 2*real(KtK+lam*DtD), for repeated
             calls it may be faster to precompute this quantity,
             leave None otherwise

    y      - a column vector, may be complex

    lam    - Tikhonov regularisation parameter

Outputs:

    x      - a real vector, a minimum (subject to positivity)
             of norm(K*x-y,2)**2 + lam*norm(D*x,2)**2

    err    - error signal norm(K*x-y,2)**2

    reg    - regularisation signal norm(D*x,2)**2

Note: for best numerical performance, scale K to have approxima-
      tely unit 2-norm, and y to have approximately unit 1-norm.

Translated from tikhonov.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    a.acharya@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=tikhonov.m

"""

from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, minimize

from spintropy import fdmat


def tikhonov(
    K: np.ndarray,
    D: np.ndarray | None,
    KtK: np.ndarray | None,
    DtD: np.ndarray | None,
    H: np.ndarray | None,
    y: np.ndarray,
    lam: int | float | np.integer | np.floating,
) -> tuple[np.ndarray, float, float]:
    """
    Tikhonov regularised solver with positivity constraint.

    Parameters
    ----------
    K : numpy.ndarray
        Kernel matrix, may be complex, shape (m, n).

    D : numpy.ndarray or None
        Regularisation matrix. If None, finite difference second
        derivative matrix is used.

    KtK : numpy.ndarray or None
        Precomputed K.conj().T @ K. If None, computed internally.

    DtD : numpy.ndarray or None
        Precomputed D.conj().T @ D. If None, computed internally.

    H : numpy.ndarray or None
        Precomputed Tikhonov Hessian 2*real(KtK + lam*DtD).
        If None, computed internally.

    y : numpy.ndarray
        Column vector, may be complex, shape (m,) or (m, 1).

    lam : float
        Tikhonov regularisation parameter (non-negative real).

    Returns
    -------
    x : numpy.ndarray
        Solution vector, shape (n,).

    err : float
        Error signal norm(K*x - y, 2)**2.

    reg : float
        Regularisation signal norm(D*x, 2)**2.
    """

    # Check consistency
    _grumble(K, D, KtK, DtD, H, y, lam)

    # Flatten y to 1D
    y = np.asarray(y).ravel()

    # Find output size
    outsize = K.shape[1]

    # Default D is the second derivative matrix
    if D is None:
        D = fdmat(outsize, 5, 2, 'wall')

    # Various repeating objects
    if KtK is None:
        KtK = K.conj().T @ K
    if DtD is None:
        DtD = D.conj().T @ D
    if H is None:
        H = 2.0 * np.real(KtK + lam * DtD)

    # Precompute K'*y for the gradient
    Kty = K.conj().T @ y

    def lsq_err(x_vec):
        """Composite Tikhonov error signal and gradient."""
        # Tikhonov error
        residual = K @ x_vec - y
        tikh = np.real(np.dot(residual.conj(), residual)) + lam * np.real(np.dot((D @ x_vec).conj(), D @ x_vec))

        # Gradient
        grad = 2.0 * np.real(KtK @ x_vec - Kty + lam * (DtD @ x_vec))

        return tikh, grad

    # Optimisation bounds (positivity constraint)
    bounds = Bounds(np.zeros(outsize), np.full(outsize, np.inf))

    # The Hessian is exact and constant, so it is supplied rather than estimated;
    # it is passed through as it came, dense or sparse, since trust-constr takes either
    def lsq_hess(_x_vec):
        """Constant Tikhonov Hessian 2*real(KtK+lambda*DtD)."""
        return H

    # Run the optimisation using a trust-region interior-point method, which
    # is the scipy method that accepts both bounds and an exact Hessian
    # DIV: 90b1f4c7e2a35d86c1047e
    result = minimize(
        lsq_err,
        x0=np.ones(outsize),
        jac=True,
        hess=lsq_hess,
        method='trust-constr',
        bounds=bounds,
        options={
            'maxiter': 100,
            'verbose': 2,
            'gtol': 1e-12,
            'xtol': 1e-12,
            'initial_barrier_parameter': 1e-14,
            'initial_barrier_tolerance': 1e-14,
        },
    )
    x = result.x

    # Error and regularisation signals
    err = float(np.linalg.norm(K @ x - y, 2) ** 2)
    reg = float(np.linalg.norm(D @ x, 2) ** 2)

    return x, err, reg


def _grumble(
    K: np.ndarray,
    D: np.ndarray | None,
    KtK: np.ndarray | None,
    DtD: np.ndarray | None,
    H: np.ndarray | None,
    y: np.ndarray,
    lam: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for tikhonov inputs."""
    for name, val in [('K', K), ('y', y), ('lam', lam)]:
        if not isinstance(val, (np.ndarray, int, float, np.integer, np.floating)):
            if val is not None:
                raise ValueError('all inputs must be numeric.')
    for name, val in [('D', D), ('KtK', KtK), ('DtD', DtD), ('H', H)]:
        if val is not None and not isinstance(val, np.ndarray):
            # Allow sparse matrices
            if not hasattr(val, 'toarray'):
                raise ValueError('all inputs must be numeric.')

    y_flat = np.asarray(y).ravel()
    if K.shape[0] != y_flat.shape[0]:
        raise ValueError('dimensions of K and y are not consistent.')
    if KtK is not None:
        kshape = KtK.shape if hasattr(KtK, 'shape') else np.asarray(KtK).shape
        if kshape[0] != kshape[1]:
            raise ValueError('KtK must be a square matrix.')
    if DtD is not None:
        dshape = DtD.shape if hasattr(DtD, 'shape') else np.asarray(DtD).shape
        if dshape[0] != dshape[1]:
            raise ValueError('DtD must be a square matrix.')
    if H is not None:
        hshape = H.shape if hasattr(H, 'shape') else np.asarray(H).shape
        if hshape[0] != hshape[1]:
            raise ValueError('H must be a square matrix.')
    if not np.isreal(lam) or not np.isscalar(lam) or lam < 0:
        raise ValueError('lambda must be a positive real scalar.')
