"""
Performs a one-step BFGS Hessian update for maximisation using
the argument and gradient increments from the previous step.
Syntax:

    H = bfgs_upd(H, dx, dg)

Parameters:

    H      - current BFGS approximation to the Hessian
             matrix corresponding to the *negative*
             Hessian of the objective; use None on the
             first call

    dx     - increment in arguments between the current
             and the previous step

    dg     - increment in gradients between the current
             and the previous step

Outputs:

    H      - updated BFGS approximation to the Hessian
             matrix corresponding to the *negative*
             Hessian of the objective

Translated from bfgs_upd.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=bfgs_upd.m

"""

from __future__ import annotations

import numpy as np


def bfgs_upd(
    H: np.ndarray | int | float | np.integer | np.floating | None,
    dx: np.ndarray | int | float | np.integer | np.floating,
    dg: np.ndarray | int | float | np.integer | np.floating,
) -> np.ndarray:
    """Apply one BFGS update to a pseudo-Hessian from a single curvature pair.

    Parameters
    ----------
    H : np.ndarray | None
        Current BFGS approximation to the Hessian matrix corresponding to the
        negative Hessian of the objective, shape (n_vars, n_vars). None on the
        first call.
    dx : np.ndarray
        Increment in the arguments between the current and the previous step,
        a real vector of n_vars elements.
    dg : np.ndarray
        Increment in the gradients between the current and the previous step,
        a real vector of n_vars elements.

    Returns
    -------
    np.ndarray
        Updated BFGS approximation to the Hessian matrix corresponding to the
        negative Hessian of the objective, shape (n_vars, n_vars).
    """

    # Check consistency
    _grumble(H, dx, dg)

    # Increments into columns
    # DIV: 66ef3fa47dd30093e8b972
    dx = np.asarray(dx, dtype=float).ravel(order='F')
    dg = np.asarray(dg, dtype=float).ravel(order='F')
    y = -dg

    # Variable count
    n_vars = dx.size

    # An empty first argument arrives as None; anything else takes a definite
    # two-dimensional shape, since a 1x1 Hessian can arrive as a bare scalar
    # DIV: aaf248bbff95f37c870f8d
    hessian: np.ndarray | None = None if _is_empty(H) else np.atleast_2d(np.asarray(H, dtype=float))

    # Curvature tolerance
    curv_rel_tol = 0.01

    # Relevant inner products
    dgdx = dg @ dx
    dgdg = dg @ dg
    dxdx = dx @ dx

    # Curvature pair validation
    pair_ok = bool(
        np.isfinite(dgdx)
        and np.isfinite(dgdg)
        and np.isfinite(dxdx)
        and (dgdg > 0)
        and (dxdx > 0)
        and (dgdx < -curv_rel_tol * np.sqrt(dgdg * dxdx))
    )

    # Return identity matrix if first pair is bad
    if (hessian is None) and (not pair_ok):
        return np.eye(n_vars)

    # Return unchanged if pair is bad
    if (hessian is not None) and (not pair_ok):
        return np.real((hessian + hessian.T) / 2)

    # Initialise Hessian estimate when absent
    if hessian is None:
        # Relevant inner products
        ydx = y @ dx
        yyy = y @ y

        # Unit matrix scaling
        if (not np.isfinite(ydx)) or (not np.isfinite(yyy)) or (ydx <= np.finfo(float).eps) or (yyy <= 0):
            # Unusable pair
            gamma = 1.0

        else:
            # Usable pair
            gamma = yyy / ydx

        # Initial Hessian guess
        hessian = gamma * np.eye(n_vars)

    # Build BFGS components
    ydx = y @ dx
    h_dx = hessian @ dx
    dx_h_dx = dx @ h_dx

    # Return unchanged if unsafe
    if (not np.isfinite(ydx)) or (ydx <= np.finfo(float).eps):
        return np.real((hessian + hessian.T) / 2)
    if (not np.isfinite(dx_h_dx)) or (dx_h_dx <= np.finfo(float).eps):
        return np.real((hessian + hessian.T) / 2)

    # Plain BFGS Hessian update
    hessian = hessian - np.outer(h_dx, h_dx) / dx_h_dx + np.outer(y, y) / ydx

    # Numerical clean-up
    # KEEP: e4ad20d16a5d062f0c6bcf
    hessian = np.real((hessian + hessian.T) / 2)

    return hessian


def _grumble(
    H: np.ndarray | int | float | np.integer | np.floating | None,
    dx: np.ndarray | int | float | np.integer | np.floating,
    dg: np.ndarray | int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement."""

    # The argument increment must be a non-empty real numeric vector
    if not _is_real_numeric_vector(dx):
        raise ValueError('dx must be a non-empty real numeric vector.')

    # The gradient increment must be a non-empty real numeric vector
    if not _is_real_numeric_vector(dg):
        raise ValueError('dg must be a non-empty real numeric vector.')

    # Both increments must refer to the same variables
    if np.asarray(dx).size != np.asarray(dg).size:
        raise ValueError('dx and dg must have the same number of elements.')

    # An empty Hessian is the documented first-call value and needs no checks
    if _is_empty(H):
        return

    # A supplied Hessian must be a real numeric square matrix, where a bare
    # scalar and a one-element array both count as 1x1
    if not _is_real_numeric(H):
        raise ValueError('H must be empty or a real square matrix.')
    matrix = np.atleast_2d(np.asarray(H))
    if (matrix.ndim != 2) or (matrix.shape[0] != matrix.shape[1]):
        raise ValueError('H must be empty or a real square matrix.')

    # A supplied Hessian must be sized by the number of variables
    if matrix.shape[0] != np.asarray(dx).size:
        raise ValueError('H dimension must match the number of elements in dx.')


def _is_empty(x: object) -> bool:
    """True for None, the empty first-call value, and for an array with no elements."""

    if x is None:
        return True
    if isinstance(x, np.ndarray):
        return bool(x.size == 0)
    return False


def _is_real_numeric(x: object) -> bool:
    """True for a real numeric number or array.

    Both properties belong to the dtype: a boolean is not numeric, and a complex
    value with a zero imaginary part is not real. A Python bool is a subclass
    of int and is caught by the dtype test rather than by isinstance.
    """

    if not isinstance(x, (int, float, np.integer, np.floating, np.ndarray)):
        return False
    dtype = np.asarray(x).dtype
    return bool(np.issubdtype(dtype, np.number)) and not np.issubdtype(dtype, np.complexfloating)


def _is_real_numeric_vector(x: object) -> bool:
    """True for a non-empty real numeric vector.

    A bare scalar, a one-dimensional array, a 1xN and an Nx1 matrix all qualify.
    """

    if not _is_real_numeric(x):
        return False
    array = np.asarray(x)
    if array.size == 0:
        return False
    if array.ndim <= 1:
        return True
    return bool(array.ndim == 2 and (array.shape[0] == 1 or array.shape[1] == 1))
