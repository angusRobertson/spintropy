"""
Converts anisotropy and asymmetry representation of a 3x3
interaction tensor (Haeberlen-Mehring convention) into the
corresponding matrix.

Euler angles should be specified in radians.

Syntax:
    M = anas2mat(iso, an, as_, alp, bet, gam)

Parameters:
    iso - isotropic part of the interaction, defined as
          (xx+yy+zz)/3 in terms of eigenvalues

    an  - interaction anisotropy, defined as zz-(xx+yy)/2
          in terms of eigenvalues

    as_ - interaction asymmetry, defined as (yy-xx)/(zz-iso)
          in terms of eigenvalues

    alp - alpha Euler angle in radians

    bet - beta Euler angle in radians

    gam - gamma Euler angle in radians

Outputs:
    M - 3x3 matrix

Translated from anas2mat.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=anas2mat.m

"""

from __future__ import annotations

import numpy as np
from spintropy import euler2dcm, isnumeric


def anas2mat(
    iso: int | float | np.integer | np.floating,
    an: int | float | np.integer | np.floating,
    as_: int | float | np.integer | np.floating,
    alp: int | float | np.integer | np.floating,
    bet: int | float | np.integer | np.floating,
    gam: int | float | np.integer | np.floating,
) -> np.ndarray:
    """Converts anisotropy-asymmetry representation into a 3x3 matrix."""

    # Check consistency
    _grumble(iso, an, as_, alp, bet, gam)

    # Compute reduced anisotropy
    ra = 2 * an / 3

    # Compute eigenvalues
    zz = iso + ra
    yy = iso - ra * (1 - as_) / 2
    xx = iso - ra * (1 + as_) / 2

    # Rotate the matrix
    R = euler2dcm(alp, bet, gam)
    M = R @ np.diag([xx, yy, zz]) @ R.T

    return M


def _grumble(
    iso: int | float | np.integer | np.floating,
    an: int | float | np.integer | np.floating,
    as_: int | float | np.integer | np.floating,
    alp: int | float | np.integer | np.floating,
    bet: int | float | np.integer | np.floating,
    gam: int | float | np.integer | np.floating,
) -> None:
    """Input validation for anas2mat."""
    for name, val in [('iso', iso), ('an', an), ('as_', as_), ('alp', alp), ('bet', bet), ('gam', gam)]:
        if not isinstance(val, (int, float, np.integer, np.floating)) or not isnumeric(val):
            raise ValueError('all inputs must be real scalars.')
        if np.iscomplex(val):
            raise ValueError('all inputs must be real scalars.')
