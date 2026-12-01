"""
Converts the C_q and eta_q quadrupolar interaction
specification convention into a 3x3 interaction matrix in Hz.

Syntax:

    Q = eeqq2nqi(C_q, eta_q, I, euler_angles)

Parameters:

    C_q          - quadrupolar coupling constant e^2*q*Q/h
                   in Hz

    eta_q        - quadrupolar tensor asymmetry parameter

    I            - spin quantum number

    euler_angles - array of three Euler angles in radians,
                   giving the orientation of the principal
                   axis frame relative to the lab frame.

Outputs:

    Q            - quadrupolar coupling tensor as a 3x3
                   matrix in Hz

Note: the denominator contains spin quantum number squared,
      meaning that the actual 3x3 interaction tensor falls
      off sharply with the nuclear spin quantum number for
      the same anisotropy parameter.

Translated from eeqq2nqi.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=eeqq2nqi.m

"""

from __future__ import annotations

import numpy as np

from spintropy import euler2dcm, isnumeric


def eeqq2nqi(
    C_q: int | float | np.integer | np.floating,
    eta_q: int | float | np.integer | np.floating,
    I: int | float | np.integer | np.floating,
    eulers: list | np.ndarray,
) -> np.ndarray:
    """Converts C_q and eta_q quadrupolar interaction parameters into
    a 3x3 interaction matrix in Hz."""

    # Check consistency
    _grumble(C_q, eta_q, I, eulers)

    # Get the eigenvalues
    XX = -C_q * (1 - eta_q) / (4 * I * (2 * I - 1))
    YY = -C_q * (1 + eta_q) / (4 * I * (2 * I - 1))
    ZZ = +C_q / (2 * I * (2 * I - 1))

    # Get the rotation matrix
    R = euler2dcm(eulers)

    # Get the quadrupole tensor matrix
    Q = R @ np.diag([XX, YY, ZZ]) @ R.T

    # Clean up small rounding errors
    Q = Q - np.eye(3) * np.trace(Q) / 3
    Q = (Q + Q.T) / 2

    return Q


def _grumble(
    C_q: int | float | np.integer | np.floating,
    eta_q: int | float | np.integer | np.floating,
    I: int | float | np.integer | np.floating,
    eulers: list | np.ndarray,
) -> None:
    """Input validation for eeqq2nqi."""

    # All inputs must be numeric
    if (
        not isinstance(C_q, (int, float, np.integer, np.floating))
        or not isinstance(eta_q, (int, float, np.integer, np.floating))
        or not isinstance(I, (int, float, np.integer, np.floating))
        or not isnumeric(C_q)
        or not isnumeric(eta_q)
        or not isnumeric(I)
    ):
        raise ValueError('all inputs must be numeric.')

    # Euler angles must be numeric
    eulers_arr = np.asarray(eulers)
    if not np.issubdtype(eulers_arr.dtype, np.number):
        raise ValueError('all inputs must be numeric.')

    # All inputs must be real
    if np.iscomplex(C_q) or np.iscomplex(eta_q) or np.iscomplex(I) or np.any(np.iscomplex(eulers_arr)):
        raise ValueError('all inputs must be real.')

    # Euler angles must have three elements
    if eulers_arr.size != 3:
        raise ValueError('eulers vector must have three elements.')

    # C_q and eta_q must be scalar
    if not np.isscalar(C_q) or not np.isscalar(eta_q):
        raise ValueError('C_q and eta_q arguments must have a single element.')

    # I must be integer or half-integer >= 1
    if not np.isscalar(I) or I < 1 or (2 * I + 1) % 1 != 0:
        raise ValueError('I must be an integer or half-integer greater or equal to 1.')
