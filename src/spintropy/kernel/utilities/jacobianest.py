"""
Estimate of the Jacobian matrix of a vector valued function of n
variables. Syntax:

    jac, err = jacobianest(fun, x0)

Parameters:

    fun  - (vector valued) analytical function to differentiate.
           fun must be a function of the vector or array x0.

    x0   - vector location at which to differentiate fun.
           If x0 is an n x m array, then fun is assumed to be
           a function of n*m variables.

Outputs:

    jac  - array of first partial derivatives of fun.
           Assuming that x0 is a vector of length p and fun
           returns a vector of length n, then jac will be an
           array of size (n, p)

    err  - vector of error estimates corresponding to each
           partial derivative in jac.

Translated from jacobianest.m

MATLAB implementation author(s):

    John D'Errico

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=jacobianest.m

"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.linalg import qr


def _grumble(fun: Callable, x0: np.ndarray) -> None:
    """Consistency enforcement."""
    if not callable(fun):
        raise ValueError('fun must be a callable.')
    if not isinstance(x0, np.ndarray) or not np.issubdtype(x0.dtype, np.number):
        raise ValueError('x0 must be numeric.')


def _swapelement(
    vec: np.ndarray, ind: int, val: int | float | complex | np.integer | np.floating | np.complexfloating
) -> np.ndarray:
    """Swaps val as column-major element ind into the array vec, which keeps its shape."""
    vec = vec.copy()
    vec.T.flat[ind] = val
    return vec


def _narrow(values: np.ndarray) -> np.ndarray:
    """Drops an imaginary part that is zero everywhere."""
    return values if np.any(values.imag) else values.real


def _magnitude_order(values: np.ndarray) -> np.ndarray:
    """Stable order by magnitude, then by angle, with NaN last.

    The first element of this order is the element of least magnitude, the
    smaller angle breaking a tie. A non-negative real array is ordered by value.
    """
    return np.lexsort((np.angle(values), np.abs(values)))


def _vec2mat(vec: np.ndarray, n: int, m: int) -> np.ndarray:
    """Forms the matrix M such that M[i, j] = vec[i + j]."""
    i, j = np.mgrid[0:n, 0:m]
    ind = i + j
    mat = vec[ind]
    if n == 1:
        mat = mat.T
    return mat


def _rombextrap(
    step_ratio: int | float | np.integer | np.floating, der_init: np.ndarray, rombexpon: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Romberg extrapolation.

    Parameters
    ----------
    step_ratio : float
        Ratio decrease in step.
    der_init : np.ndarray
        Initial derivative estimates.
    rombexpon : list of int
        Higher order terms to cancel using the Romberg step.

    Returns
    -------
    der_romb : np.ndarray
        Derivative estimates returned.
    errest : np.ndarray
        Error estimates.
    """
    srinv = 1.0 / step_ratio
    nexpon = len(rombexpon)
    rmat = np.ones((nexpon + 2, nexpon + 1))

    # Two Romberg terms
    rmat[1, 1:3] = srinv ** np.array(rombexpon)
    rmat[2, 1:3] = srinv ** (2 * np.array(rombexpon))
    rmat[3, 1:3] = srinv ** (3 * np.array(rombexpon))

    # QR factorization used for the extrapolation as well
    # as the uncertainty estimates
    qromb, rromb = qr(rmat, mode='economic')

    # This does the extrapolation to a zero step size
    ne = len(der_init)
    rhs = _vec2mat(der_init, nexpon + 2, ne - (nexpon + 2))
    rombcoefs = np.linalg.solve(rromb, qromb.T @ rhs)
    der_romb = rombcoefs[0, :].conj()

    # Uncertainty estimate of derivative prediction
    s = np.sqrt(np.sum((rhs - rmat @ rombcoefs) ** 2, axis=0))
    rinv = np.linalg.solve(rromb, np.eye(nexpon + 1))
    cov1 = np.sum(rinv**2, axis=1)
    errest = s.conj() * 12.7062047361747 * np.sqrt(cov1[0])

    return der_romb, errest


def jacobianest(fun: Callable, x0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate of the Jacobian matrix of a vector valued function of
    n variables.

    Parameters
    ----------
    fun : callable
        Vector valued analytical function to differentiate. ``fun`` must
        be a function of the vector or array ``x0``.
    x0 : np.ndarray
        Vector location at which to differentiate ``fun``. If ``x0`` is
        an n x m array, then ``fun`` is assumed to be a function of
        n * m variables.

    Returns
    -------
    jac : np.ndarray
        Array of first partial derivatives of ``fun``. Assuming that
        ``x0`` is a vector of length p and ``fun`` returns a vector
        of length n, then ``jac`` will be an array of size (n, p).
    err : np.ndarray
        Vector of error estimates corresponding to each partial
        derivative in ``jac``.

    References
    ----------
    John D'Errico
    https://spindynamics.org/wiki/index.php?title=jacobianest.m
    """
    # Check consistency
    _grumble(fun, x0)

    # Integer arrays are differentiated in double precision
    if np.issubdtype(x0.dtype, np.integer):
        x0 = x0.astype(np.float64)

    # Get the length of x0 for the size of jac
    x0_flat = x0.ravel(order='F').copy()
    nx = x0_flat.size

    # Finite difference gridding
    max_step = 100
    step_ratio = 2.0000001
    relativedelta = max_step * step_ratio ** np.arange(0, -26, -1)
    nsteps = len(relativedelta)

    # Get fun at the center point
    f0 = np.asarray(fun(x0)).ravel(order='F')
    n = len(f0)
    if n == 0:
        # empty begets empty
        jac = np.zeros((0, nx))
        err = jac.copy()
        return jac, err

    # Total number of derivatives we will need to take
    jac = np.zeros((n, nx), dtype=complex)
    err = np.zeros((n, nx), dtype=complex)
    for i in range(nx):
        x0_i = x0_flat[i]
        if x0_i != 0:
            delta = x0_i * relativedelta
        else:
            delta = relativedelta

        # Evaluate at each step, centered around x0_i
        # difference to give a second order estimate
        fdel = np.zeros((n, nsteps), dtype=complex)
        for j in range(nsteps):
            fdif = np.asarray(fun(_swapelement(x0, i, x0_i + delta[j]))) - np.asarray(
                fun(_swapelement(x0, i, x0_i - delta[j]))
            )
            fdel[:, j] = fdif.ravel(order='F')

        # These are pure second order estimates of the first derivative
        derest = _narrow(fdel) * np.tile(0.5 / delta, (n, 1))

        # Use Romberg extrapolation to improve the estimates to 6th order
        for j in range(n):
            der_romb, errest = _rombextrap(step_ratio, _narrow(derest[j, :]), [2, 4])

            # Trim off 3 estimates at each end of the scale
            nest = len(der_romb)
            trim = list(range(3)) + list(range(nest - 3, nest))
            tags = _magnitude_order(der_romb) if np.iscomplexobj(der_romb) else np.argsort(der_romb)
            der_romb_sorted = der_romb[tags]
            mask = np.ones(nest, dtype=bool)
            for t in trim:
                if t < nest:
                    mask[t] = False
            der_romb_trimmed = der_romb_sorted[mask]
            errest_trimmed = errest[tags][mask]

            # Pick the estimate with the lowest predicted error
            ind = _magnitude_order(errest_trimmed)[0]
            err[j, i] = errest_trimmed[ind]
            jac[j, i] = der_romb_trimmed[ind]

    return _narrow(jac), _narrow(err)
