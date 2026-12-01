"""
Calculates an approximation to the Newton-Raphson search
direction for maximising a function using past gradients
to build a serviceable substitute to a Hessian. The Hes-
sian matrix is not formed explicitly. Syntax:

    direction = lbfgs(dx_hist, dg_hist, g)

Parameters:

    dx_hist         - history of x increments, a stack
                      of column vectors (as columns of a
                      2D array), from the latest to the
                      earliest

    dg_hist         - history of gradient increments,
                      a stack of column vectors (as
                      columns of a 2D array), from
                      the latest to the earliest

    g               - current gradient, a 1D array

Outputs:

    direction       - LBFGS approximation to the
                      maximisation step vector

Translated from lbfgs.m

MATLAB implementation author(s):

    david.goodwin@inano.au.dk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=lbfgs.m

"""

from __future__ import annotations

import numpy as np


def lbfgs(dx_hist: np.ndarray, dg_hist: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Compute the L-BFGS search direction.

    Parameters
    ----------
    dx_hist : np.ndarray
        History of x increments, shape (n_vars, n_hist).
    dg_hist : np.ndarray
        History of gradient increments, shape (n_vars, n_hist).
    g : np.ndarray
        Current gradient vector, shape (n_vars,).

    Returns
    -------
    np.ndarray
        L-BFGS approximation to the maximisation step vector, shape (n_vars,).
    """
    # Check consistency
    _grumble(dx_hist, dg_hist, g)

    # Curv. tolerance
    curv_rel_tol = 0.01

    # Relevant inner products
    dgdx = np.sum(dg_hist * dx_hist, axis=0)
    dgdg = np.sum(dg_hist * dg_hist, axis=0)
    dxdx = np.sum(dx_hist * dx_hist, axis=0)

    # Curvature pair validation
    valid = (
        np.isfinite(dgdx)
        & np.isfinite(dgdg)
        & np.isfinite(dxdx)
        & (dgdg > 0)
        & (dxdx > 0)
        & (dgdx < -curv_rel_tol * np.sqrt(dgdg * dxdx))
    )

    # Dropping bad pairs
    dx_hist = dx_hist[:, valid]
    dg_hist = dg_hist[:, valid]

    # Return steepest ascent
    # if all pairs are bad
    if dx_hist.shape[1] == 0:
        return g.copy()

    # Initialize variables
    N = dx_hist.shape[1]
    alpha = np.zeros(N)
    p = np.zeros(N)

    # Make a working copy of g
    q = g.copy()

    # Loop over history
    for n in range(N):
        p[n] = 1.0 / (dg_hist[:, n] @ dx_hist[:, n])
        # DIV: 4e95bd72fa728fe2f3b469
        alpha[n] = p[n] * (dx_hist[:, n] @ q)
        q = q - alpha[n] * dg_hist[:, n]

    # Scaling of initial Hessian (identity matrix)
    p_k = (dg_hist[:, 0] @ dx_hist[:, 0]) / np.sum(dg_hist[:, 0] ** 2)

    # Direction
    direction = p_k * q
    for n in range(N - 1, -1, -1):
        # DIV: 3e0e4951ad423f60a4111c
        b = p[n] * (dg_hist[:, n] @ direction)
        direction = direction + dx_hist[:, n] * (alpha[n] - b)

    # Convert to ascent
    direction = -direction

    return direction


def _grumble(dx_hist: np.ndarray, dg_hist: np.ndarray, g_new: np.ndarray) -> None:
    """Consistency enforcement."""
    if dx_hist.shape[1] != dg_hist.shape[1] or g_new.ndim != 1:
        raise ValueError('all vector inputs must be column vector arrays.')
    if dx_hist.size != 0 and (dx_hist.shape[0] != g_new.shape[0] or dg_hist.shape[0] != g_new.shape[0]):
        raise ValueError('dx_hist and dg_hist must have the same number of rows as g_new.')
    if not (np.isrealobj(dx_hist) and np.isrealobj(dg_hist) and np.isrealobj(g_new)):
        raise ValueError('all vector inputs must be real.')
    if not (np.all(np.isfinite(dx_hist)) and np.all(np.isfinite(dg_hist)) and np.all(np.isfinite(g_new))):
        raise ValueError('all vector inputs must be finite.')
