"""
RFO regularisation for Newton-Raphson Hessian and gradient pairs.

Syntax:

    H, data = hessreg(spin_system, H, g, data)

Parameters:

    H    - Hessian matrix to be regularised

    g    - gradient computed at the same point as H

    data - diagnostic data structure (dict)

Outputs:

    H    - regularised Hessian

    data - updated diagnostic data structure with
           data['count']['rfo'] incremented by the number
           of RFO iterations taken

Translated from hessreg.m

MATLAB implementation author(s):

    david.goodwin@inano.au.dk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=hessreg.m

"""

from __future__ import annotations

import warnings

import numpy as np


def hessreg(
    spin_system: dict,
    H: np.ndarray,
    g: np.ndarray,
    data: dict,
) -> tuple[np.ndarray, dict]:
    """Regularise a Hessian using the RFO (Rational Function Optimization)
    method.

    Parameters
    ----------
    spin_system : dict
        Spinach data object with control parameters.
    H : np.ndarray
        Hessian matrix to be regularised.
    g : np.ndarray
        Gradient vector computed at the same point as H.
    data : dict
        Diagnostic data structure.

    Returns
    -------
    H : np.ndarray
        Regularised Hessian.
    data : dict
        Updated diagnostic data structure.
    """
    # Check consistency
    _grumble(H, g)

    # Take an integer Hessian as a double
    # DIV: e7a97629c781fa36ca1755
    if np.issubdtype(H.dtype, np.integer):
        H = H.astype(np.float64)

    # Set shorthands
    alpha = spin_system['control']['reg_alpha']
    phi = spin_system['control']['reg_phi']
    max_iter = spin_system['control']['reg_max_iter']
    max_cond = spin_system['control']['reg_max_cond']

    # Check if RFO is needed
    try:
        np.linalg.cholesky(H)
        pos_def = True
    except np.linalg.LinAlgError:
        pos_def = False

    if pos_def and (np.linalg.cond(H, 2) < max_cond):
        return H, data

    # Start RFO iteration loop
    for ind in range(max_iter):
        # Make auxiliary Hessian
        n = H.shape[0]
        H_aug = np.zeros((n + 1, n + 1), dtype=H.dtype)
        H_aug[:n, :n] = (alpha**2) * H
        H_aug[:n, n] = alpha * g
        H_aug[n, :n] = alpha * g
        H_aug[n, n] = 0.0

        # Calculate eigenvalue shift
        eigvals = np.linalg.eigvalsh(H_aug)
        sigma = min(0.0, np.min(eigvals))

        # Apply eigenvalue shift
        H_aug = H_aug - sigma * np.eye(n + 1)

        # Truncate and scale back
        H = H_aug[:n, :n] / (alpha**2)

        # Update alpha
        alpha = alpha * phi

        # Increment the counter
        data['count']['rfo'] = data['count']['rfo'] + 1

        # Break if condition number reached
        if np.linalg.cond(H, 2) < max_cond:
            break

    # Clean up the result
    H = np.real(H + H.T) / 2

    # Warn if the target condition number was not reached
    if np.linalg.cond(H, 2) >= max_cond:
        warnings.warn('RFO regularisation failed to reach the target condition number.')

    return H, data


def _grumble(H: np.ndarray, g: np.ndarray) -> None:
    """Consistency enforcement."""
    if (not np.isrealobj(H)) or (H.shape[0] != H.shape[1]):
        raise ValueError('H must be a real square symmetric matrix.')
    if not np.allclose(H, H.T):
        raise ValueError('H must be a real square symmetric matrix.')
    if (not np.isrealobj(g)) or (g.ndim != 1):
        raise ValueError('g must be a real column vector.')
    if g.size != H.shape[0]:
        raise ValueError('dimensions of g and H must match.')
