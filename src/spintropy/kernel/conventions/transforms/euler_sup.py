"""
Superposition of ZYZ active Euler rotations.

Syntax:

    rot_cmp = euler_sup(rot_one, rot_two)

Parameters:

    rot_one   - first Euler angle set [alpha beta gamma],
                radians, ZYZ active convention

    rot_two   - second Euler angle set [alpha beta gamma],
                radians, ZYZ active convention

Outputs:

    rot_cmp   - three-element array [alpha, beta, gamma]
                of the composite rotation, radians

Note: rotations are applied in the supplied order

                v_rot = R_two @ R_one @ v

      therefore the composite matrix is

                R_comp = R_two @ R_one

Translated from euler_sup.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=euler_sup.m

"""

from __future__ import annotations

import numpy as np

from spintropy import dcm2euler, euler2dcm
from spintropy import mmod


def euler_sup(rot_one: np.ndarray, rot_two: np.ndarray) -> np.ndarray:
    """Superposition of two ZYZ active Euler rotations.

    Parameters
    ----------
    rot_one : np.ndarray
        First Euler angle set [alpha, beta, gamma] in radians,
        ZYZ active convention. Applied first.
    rot_two : np.ndarray
        Second Euler angle set [alpha, beta, gamma] in radians,
        ZYZ active convention. Applied second.

    Returns
    -------
    rot_cmp : np.ndarray
        Three-element array [alpha, beta, gamma] of the composite
        rotation in radians, wrapped into [-pi, pi], with an exact
        +pi staying +pi and an exact -pi staying -pi.
    """

    # Check consistency
    _grumble(rot_one, rot_two)

    # Cast to row vectors
    rot_one = np.asarray(rot_one, dtype=float).reshape(-1, order='F')
    rot_two = np.asarray(rot_two, dtype=float).reshape(-1, order='F')

    # Wrap both angle sets
    rot_one = _wrap_to_pi(rot_one)
    rot_two = _wrap_to_pi(rot_two)

    # Build DCMs for both
    dcm_one = euler2dcm(rot_one)
    dcm_two = euler2dcm(rot_two)

    # Compose the rotations
    dcm_comp = dcm_two @ dcm_one

    # Handle identity rotation special case
    if np.all(np.abs(np.diag(dcm_comp) - np.array([1.0, 1.0, 1.0])) < 1e-12):
        # Identity rotation
        rot_cmp = np.array([np.pi / 2, 0.0, -np.pi / 2])

    # Handle the singular beta=pi branch
    elif (
        (np.abs(dcm_comp[2, 2] + 1) < 1e-12)
        and (np.abs(rot_one[0] - rot_two[0]) < 1e-12)
        and (np.abs(rot_one[2] - rot_two[2]) < 1e-12)
    ):
        # Recover alpha-gamma from both matrix elements
        alpha_m_gamma = np.arctan2(-dcm_comp[1, 0], -dcm_comp[0, 0])

        # Recover the third angle
        gam = -alpha_m_gamma / 2

        # Return special case
        rot_cmp = np.array([-gam, np.pi, gam])

    else:
        # Process the rest normally
        rot_cmp = dcm2euler(dcm_comp)

    # Wrap output into [-pi,pi]
    rot_cmp = _wrap_to_pi(rot_cmp)

    return rot_cmp


def _wrap_to_pi(angles: np.ndarray) -> np.ndarray:
    """MATLAB's wrapToPi, including its treatment of the interval ends.

    Angles already inside [-pi, pi] are returned untouched, so an exact
    +pi stays +pi. Everything else is shifted by a whole multiple of
    2*pi, with odd positive multiples of pi landing on +pi and odd
    negative multiples on -pi.

    DIV: 9e02b1a6c5df3477b8ce41
    """

    # Copy in double precision, since the wrap writes into the result
    wrapped = np.array(angles, dtype=float)

    # Only angles outside the closed interval are touched at all
    outside = (wrapped < -np.pi) | (np.pi < wrapped)

    # Shift into [0, 2*pi] about pi, then shift back
    wrapped[outside] = _wrap_to_2pi(wrapped[outside] + np.pi) - np.pi

    return wrapped


def _wrap_to_2pi(angles: np.ndarray) -> np.ndarray:
    """MATLAB's wrapTo2Pi, in terms of which this file writes wrapToPi.

    Wraps into [0, 2*pi], sending a positive input that lands on zero to
    2*pi rather than to zero. In _wrap_to_pi that asymmetry sends an odd
    multiple of pi beyond +pi to +pi and one beyond -pi to -pi; +pi and
    -pi themselves are never wrapped.

    DIV: 9e02b1a6c5df3477b8ce41
    """

    # Remember which inputs were strictly positive before the modulo
    positive_input = angles > 0

    # mmod zeroes a remainder within round-off of a whole number of turns
    wrapped = mmod(angles, 2 * np.pi)

    # A positive input that wrapped onto zero belongs at the far end
    wrapped[(wrapped == 0) & positive_input] = 2 * np.pi

    return wrapped


def _grumble(rot_one: np.ndarray, rot_two: np.ndarray) -> None:
    """Consistency enforcement for euler_sup inputs."""

    # rot_one must be a real finite numeric vector with three elements
    if not _is_finite_real_triplet(rot_one):
        raise ValueError('rot_one must be a real finite vector with three elements.')

    # rot_two must be a real finite numeric vector with three elements
    if not _is_finite_real_triplet(rot_two):
        raise ValueError('rot_two must be a real finite vector with three elements.')


def _is_finite_real_triplet(value: object) -> bool:
    """True for a finite real 3-vector, the only angle set the grumble accepts.

    A vector here is an array of zero or one dimensions, or a
    two-dimensional array with a singleton dimension.
    """

    # Only a numpy array qualifies, never a list
    if not isinstance(value, np.ndarray):
        return False

    # Numeric and real are properties of the dtype, not of the value
    if not _is_real_numeric(value):
        return False

    # A vector has at most one non-singleton dimension
    if not (value.ndim <= 1 or (value.ndim == 2 and 1 in value.shape)):
        return False

    # There must be exactly three elements
    if value.size != 3:
        return False

    # Inf and NaN are rejected alike
    return bool(np.all(np.isfinite(value)))


def _is_real_numeric(array: np.ndarray) -> bool:
    """True for a numeric array whose dtype is not complex.

    Realness is a property of the dtype, so complex(1,0) is not real, and a
    boolean array is not numeric.
    """

    return bool(np.issubdtype(array.dtype, np.number)) and not np.issubdtype(array.dtype, np.complexfloating)
