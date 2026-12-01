"""
Calculates a BFGS approximation to the Newton-Raphson search direction for
maximising a function using past gradients to build a serviceable substitute
to a Hessian. Unlike LBFGS, the pseudo-Hessian matrix is formed explicitly.

Syntax:

    H = bfgs(dx_hist, dg_hist, g)

Parameters:

    dx_hist  - history of x increments, a stack of column
               vectors (as columns of a 2D array), from
               the latest to the earliest

    dg_hist  - history of gradient increments, a stack of
               column vectors (as columns of a 2D array),
               from the latest to the earliest

    g        - current gradient (used for sizing)

Outputs:

    H        - BFGS approximation to the Hessian matrix
               corresponding to the *negative* Hessian of
               the objective. The corresponding ascent
               direction is obtained as: solve(H, g)

Translated from bfgs.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=bfgs.m

"""

from __future__ import annotations

import numpy as np


def bfgs(dx_hist: np.ndarray, dg_hist: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Build an explicit BFGS pseudo-Hessian from a curvature-pair history.

    Parameters
    ----------
    dx_hist : np.ndarray
        History of x increments, shape (n_vars, n_hist), latest column first.
    dg_hist : np.ndarray
        History of gradient increments, shape (n_vars, n_hist), latest first.
    g : np.ndarray
        Current gradient vector, shape (n_vars,); used for sizing only.

    Returns
    -------
    np.ndarray
        BFGS approximation to the negative Hessian, shape (n_vars, n_vars).
    """
    # Check consistency
    _grumble(dx_hist, dg_hist, g)

    # A one-dimensional history holds a single pair
    if dx_hist.ndim == 1:
        dx_hist = dx_hist.reshape(-1, 1)
    if dg_hist.ndim == 1:
        dg_hist = dg_hist.reshape(-1, 1)

    # Curvature tolerance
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

    # Return identity if all pairs are bad
    if dx_hist.size == 0:
        return np.eye(g.size)

    # Dimension and history length
    n_vars = g.size
    n_hist = dx_hist.shape[1]

    # Pull the first curvature pair
    dx = dx_hist[:, 0]
    dg = -dg_hist[:, 0]

    # Inner products
    dgdx_first = dg @ dx
    dgdg_first = dg @ dg

    # Unit matrix scaling
    if (
        (not np.isfinite(dgdx_first))
        or (not np.isfinite(dgdg_first))
        or (dgdx_first <= np.finfo(float).eps)
        or (dgdg_first <= 0)
    ):
        # Bad pair
        gamma = 1.0

    else:
        # Good pair
        gamma = dgdg_first / dgdx_first

    # Initial guess
    H = gamma * np.eye(n_vars)

    # BFGS updates, applied from the earliest pair to the latest
    # KEEP: a682ca319158e957c33b72
    for k in range(n_hist - 1, -1, -1):
        # Pull next curvature pair
        dx = dx_hist[:, k]
        dg = -dg_hist[:, k]

        # Make BFGS components
        dgdx_pair = dg @ dx
        h_dx = H @ dx
        dx_h_dx = dx @ h_dx

        # Run pair validity checks to protect numerics
        if (not np.isfinite(dgdx_pair)) or (dgdx_pair <= np.finfo(float).eps):
            continue
        if (not np.isfinite(dx_h_dx)) or (dx_h_dx <= np.finfo(float).eps):
            continue

        # Plain BFGS Hessian update
        H = H - np.outer(h_dx, h_dx) / dx_h_dx + np.outer(dg, dg) / dgdx_pair

        # Numerical clean-up
        H = np.real((H + H.T) / 2)

    return H


def _grumble(dx_hist: np.ndarray, dg_hist: np.ndarray, g_new: np.ndarray) -> None:
    """Consistency enforcement."""

    # Number of pairs in a history, one for a one-dimensional array and -1 for an invalid one
    def n_pairs(hist: object) -> int:
        if not isinstance(hist, np.ndarray):
            return -1
        if hist.ndim == 1:
            return 1
        if hist.ndim == 2:
            return hist.shape[1]
        return -1

    if not isinstance(g_new, np.ndarray) or g_new.ndim != 1:
        raise ValueError('all vector inputs must be column vector arrays.')
    if n_pairs(dx_hist) < 0 or n_pairs(dx_hist) != n_pairs(dg_hist):
        raise ValueError('all vector inputs must be column vector arrays.')
    if dx_hist.size != 0 and (dx_hist.shape[0] != g_new.shape[0] or dg_hist.shape[0] != g_new.shape[0]):
        raise ValueError('dx_hist and dg_hist must have the same number of rows as g_new.')
    if not (np.isrealobj(dx_hist) and np.isrealobj(dg_hist) and np.isrealobj(g_new)):
        raise ValueError('all vector inputs must be real.')
    if not (np.all(np.isfinite(dx_hist)) and np.all(np.isfinite(dg_hist)) and np.all(np.isfinite(g_new))):
        raise ValueError('all vector inputs must be finite.')
