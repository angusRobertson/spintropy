"""
Converts span and skew representation of a 3x3 interaction
tensor (Herzfeld-Berger convention) into the corresponding matrix.

Euler angles should be specified in radians.

Syntax:
    M = spsk2mat(iso, sp, sk, alp, bet, gam)

Parameters:
    iso - isotropic part of the interaction, defined as
          (xx+yy+zz)/3 in terms of eigenvalues

    sp  - interaction span, defined as the difference between
          the largest and the smallest eigenvalue

    sk  - interaction skew, defined as 3*(yy-iso)/sp where
          yy is the middle eigenvalue

    alp - alpha Euler angle in radians

    bet - beta Euler angle in radians

    gam - gamma Euler angle in radians

Outputs:
    M - 3x3 matrix

Note: the reverse transformation is ill-defined.

Translated from spsk2mat.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=spsk2mat.m

"""

from __future__ import annotations

import numpy as np
from spintropy import euler2dcm, isnumeric


def spsk2mat(
    iso: int | float | np.integer | np.floating,
    sp: int | float | np.integer | np.floating,
    sk: int | float | np.integer | np.floating,
    alp: int | float | np.integer | np.floating,
    bet: int | float | np.integer | np.floating,
    gam: int | float | np.integer | np.floating,
) -> np.ndarray:
    """Converts span-skew representation into a 3x3 matrix."""

    # Check consistency
    _grumble(iso, sp, sk, alp, bet, gam)

    # Compute eigenvalues
    xx = iso - (1 / 6) * (3 + sk) * sp
    yy = iso + sk * sp / 3
    zz = iso + (1 / 6) * (3 - sk) * sp

    # Rotate the matrix
    R = euler2dcm(alp, bet, gam)
    M = R @ np.diag([xx, yy, zz]) @ R.T

    return M


def _grumble(
    iso: int | float | np.integer | np.floating,
    sp: int | float | np.integer | np.floating,
    sk: int | float | np.integer | np.floating,
    alp: int | float | np.integer | np.floating,
    bet: int | float | np.integer | np.floating,
    gam: int | float | np.integer | np.floating,
) -> None:
    """Input validation for spsk2mat."""
    for name, val in [('iso', iso), ('sp', sp), ('sk', sk), ('alp', alp), ('bet', bet), ('gam', gam)]:
        if not isinstance(val, (int, float, np.integer, np.floating)) or not isnumeric(val):
            raise ValueError('all inputs must be real scalars.')
        if np.iscomplex(val):
            raise ValueError('all inputs must be real scalars.')
    if abs(sk) > 1:
        raise ValueError('skew cannot be outside [-1,+1] interval.')
    if sp < 0:
        raise ValueError('span must be positive.')
