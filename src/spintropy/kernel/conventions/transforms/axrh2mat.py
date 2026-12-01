"""
Converts axiality and rhombicity representation of a 3x3
interaction tensor into the corresponding matrix.

Syntax:
    M = axrh2mat(iso, ax, rh, alp, bet, gam)

Parameters:
    iso - isotropic part of the interaction, defined as
          (xx+yy+zz)/3 in terms of eigenvalues

    ax  - interaction axiality, defined as 2*zz-(xx+yy)
          in terms of eigenvalues (Mehring order)

    rh  - interaction rhombicity, defined as (yy-xx) in
          terms of eigenvalues (Mehring order)

    alp - alpha Euler angle in radians

    bet - beta Euler angle in radians

    gam - gamma Euler angle in radians

Outputs:
    M - 3x3 matrix

Note: the inverse transformation is ill-defined.

Translated from axrh2mat.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=axrh2mat.m

"""

from __future__ import annotations

import numpy as np
from spintropy import euler2dcm, isnumeric


def axrh2mat(
    iso: int | float | np.integer | np.floating,
    ax: int | float | np.integer | np.floating,
    rh: int | float | np.integer | np.floating,
    alp: int | float | np.integer | np.floating,
    bet: int | float | np.integer | np.floating,
    gam: int | float | np.integer | np.floating,
) -> np.ndarray:
    """Converts axiality-rhombicity representation into a 3x3 matrix."""

    # Check consistency
    _grumble(iso, ax, rh, alp, bet, gam)

    # Compute eigenvalues
    xx = iso - (ax + 3 * rh) / 6
    yy = iso - (ax - 3 * rh) / 6
    zz = iso + ax / 3

    # Rotate the molecule
    R = euler2dcm(alp, bet, gam)
    M = R @ np.diag([xx, yy, zz]) @ R.T

    # Tidy up
    M = (M + M.T) / 2

    return M


def _grumble(
    iso: int | float | np.integer | np.floating,
    ax: int | float | np.integer | np.floating,
    rh: int | float | np.integer | np.floating,
    alp: int | float | np.integer | np.floating,
    bet: int | float | np.integer | np.floating,
    gam: int | float | np.integer | np.floating,
) -> None:
    """Input validation for axrh2mat."""
    for name, val in [('iso', iso), ('ax', ax), ('rh', rh), ('alp', alp), ('bet', bet), ('gam', gam)]:
        if not isinstance(val, (int, float, np.integer, np.floating)) or not isnumeric(val):
            raise ValueError('all inputs must be real scalars.')
        if np.iscomplex(val):
            raise ValueError('all inputs must be real scalars.')

    if rh < 0:
        raise ValueError('rhombicity cannot be negative.')
    if ax < rh:
        raise ValueError('rhombicity cannot exceed axiality.')
