"""
Converts Euler angles (ZYZ active convention) into
a unit quaternion in the active convention, matching euler2dcm.

Syntax:

    q = euler2qter(alpha, beta, gamma)

                    OR

    q = euler2qter([alpha, beta, gamma])

Parameters:

    alpha, beta, gamma - Euler angles in radians (ZYZ active
                         convention), scalars or column vec-
                         tors of equal length

Outputs:

    q                  - dict with four keys 'u', 'i', 'j', 'k'
                         giving the four components of the
                         quaternion; for column vector inputs
                         each value is a column vector

Note: the quaternion returned represents the same rotation as
      euler2dcm(alpha, beta, gamma); it is converted into that
      matrix by qter2dcm.

Translated from euler2qter.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=euler2qter.m

"""

from __future__ import annotations

import numpy as np


def euler2qter(
    *args: int | float | np.integer | np.floating | list | np.ndarray,
) -> dict[str, float | np.ndarray]:
    """Converts Euler angles (ZYZ active convention) into a unit
    quaternion."""

    # Adapt to the input style
    if len(args) == 1:
        # Assume that a single input is a 3-vector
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

    # A 1-D array and a single column are the same column, so pair them element by element
    alp, bet, gam = np.asarray(alp), np.asarray(bet), np.asarray(gam)
    if not alp.shape == bet.shape == gam.shape:
        alp, bet, gam = alp.reshape(-1, 1), bet.reshape(-1, 1), gam.reshape(-1, 1)

    # Compute the quaternion
    q: dict[str, float | np.ndarray] = {}
    q['u'] = np.cos(bet / 2) * np.cos((alp + gam) / 2)
    q['i'] = np.sin(bet / 2) * np.sin((gam - alp) / 2)
    q['j'] = np.sin(bet / 2) * np.cos((gam - alp) / 2)
    q['k'] = np.cos(bet / 2) * np.sin((alp + gam) / 2)

    return q


def _grumble(
    alp: int | float | np.integer | np.floating | np.ndarray,
    bet: int | float | np.integer | np.floating | np.ndarray,
    gam: int | float | np.integer | np.floating | np.ndarray,
) -> None:
    """Input validation for euler2qter."""
    for angle in (alp, bet, gam):
        value = np.asarray(angle)
        if (
            not np.issubdtype(value.dtype, np.number)
            or not np.isrealobj(value)
            or value.ndim > 2
            or (value.ndim == 2 and value.shape[1] != 1)
        ):
            raise ValueError('Euler angles must be real scalars or column vectors.')
    if (np.asarray(alp).size != np.asarray(bet).size) or (np.asarray(bet).size != np.asarray(gam).size):
        raise ValueError('alpha, beta, and gamma must have the same number of elements.')
