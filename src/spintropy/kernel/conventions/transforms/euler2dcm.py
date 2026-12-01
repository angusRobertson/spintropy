"""
Converts Euler angles (ZYZ active convention) into
a direction cosine matrix.

Syntax:

    R = euler2dcm(alpha, beta, gamma)

                    OR

    R = euler2dcm(angles)

Parameters:

    alpha, beta, gamma - Euler angles in radians (ZYZ
                         active convention)

    angles             - a 3-element array or list of
                         Euler angles [alpha, beta, gamma]

Outputs:

    R                  - direction cosine matrix (3x3 ndarray)

Note: the resulting rotation matrix is to be used as follows:

        v = R @ v     (for 3x1 vectors)
        A = R @ A @ R.T  (for 3x3 interaction tensors)

Translated from euler2dcm.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=euler2dcm.m

"""

from __future__ import annotations

import numpy as np
from jaxtyping import Float

from spintropy import isnumeric


def euler2dcm(*args: int | float | np.integer | np.floating | list | np.ndarray) -> Float[np.ndarray, '3 3']:
    """Converts Euler angles (ZYZ active convention) into a direction
    cosine matrix."""

    # Adapt to the input style
    if len(args) == 1:
        # Assume that a single input is a 3-element array
        angles = np.asarray(args[0]).ravel()
        alp = angles[0]
        bet = angles[1]
        gam = angles[2]
    elif len(args) == 3:
        # Assume that three inputs are Euler angles
        alp = args[0]
        bet = args[1]
        gam = args[2]
    else:
        # Bomb out in all other cases
        raise ValueError('incorrect number of input arguments.')

    # Check consistency
    _grumble(alp, bet, gam)

    # Build the individual rotation matrices,
    # as per Brink & Satchler, Fig 1a
    # CCW around Z
    R_alpha = np.array([[np.cos(alp), -np.sin(alp), 0], [np.sin(alp), np.cos(alp), 0], [0, 0, 1]])

    # CCW around Y
    R_beta = np.array([[np.cos(bet), 0, np.sin(bet)], [0, 1, 0], [-np.sin(bet), 0, np.cos(bet)]])

    # CCW around Z
    R_gamma = np.array([[np.cos(gam), -np.sin(gam), 0], [np.sin(gam), np.cos(gam), 0], [0, 0, 1]])

    # Build the direction cosine matrix
    R = R_alpha @ R_beta @ R_gamma

    return R


def _grumble(
    alp: int | float | np.integer | np.floating,
    bet: int | float | np.integer | np.floating,
    gam: int | float | np.integer | np.floating,
) -> None:
    """Input validation for euler2dcm."""
    if (not np.isscalar(alp)) or (not np.isscalar(bet)) or (not np.isscalar(gam)):
        raise ValueError('all inputs must have one element.')
    if not (
        isinstance(alp, (int, float, np.integer, np.floating))
        and isinstance(bet, (int, float, np.integer, np.floating))
        and isinstance(gam, (int, float, np.integer, np.floating))
        and isnumeric(alp)
        and isnumeric(bet)
        and isnumeric(gam)
    ):
        raise ValueError('all inputs must be numeric.')
    if np.iscomplex(alp) or np.iscomplex(bet) or np.iscomplex(gam):
        raise ValueError('all inputs must be real.')
