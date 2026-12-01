"""
Checks whether two ZYZ active Euler angle sets specify
the same rotation.

Syntax:

    answer = euler_equiv(eulers_a, eulers_b, tol)

Parameters:

    eulers_a   - first Euler angle set [alpha beta gamma],
                 radians, ZYZ active convention

    eulers_b   - second Euler angle set [alpha beta gamma],
                 radians, ZYZ active convention

    tol        - non-negative angular tolerance, radians

Outputs:

    answer     - true if the relative rotation angle between
                 the two rotations is not greater than tol

Note: Euler angles are not unique, and so this function compares
      the rotations produced by euler2dcm(), not the angles
      themselves.

Translated from euler_equiv.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=euler_equiv.m

"""

from __future__ import annotations

import numpy as np

from spintropy import euler2dcm


def euler_equiv(
    eulers_a: np.ndarray,
    eulers_b: np.ndarray,
    tol: int | float | np.integer | np.floating | np.ndarray,
) -> bool:
    """Checks whether two ZYZ active Euler angle sets specify the same rotation.

    Parameters
    ----------
    eulers_a : np.ndarray
        First Euler angle set [alpha, beta, gamma] in radians,
        ZYZ active convention.
    eulers_b : np.ndarray
        Second Euler angle set [alpha, beta, gamma] in radians,
        ZYZ active convention.
    tol : int | float | np.integer | np.floating | np.ndarray
        Non-negative angular tolerance in radians. A size-one array
        is accepted.

    Returns
    -------
    answer : bool
        True when the relative rotation angle between the two
        rotations is not greater than tol.
    """

    # Check consistency
    _grumble(eulers_a, eulers_b, tol)

    # Cast Euler angles to row vectors
    eulers_a = np.asarray(eulers_a, dtype=float).reshape(-1, order='F')
    eulers_b = np.asarray(eulers_b, dtype=float).reshape(-1, order='F')

    # Build direction cosine matrices
    dcm_a = euler2dcm(eulers_a)
    dcm_b = euler2dcm(eulers_b)

    # Compute the relative rotation
    dcm_rel = dcm_b @ dcm_a.conj().T

    # Collect twice the rotation axis from the antisymmetric part
    # KEEP: abc26f538597402eb6f471
    axis_vector = np.array(
        [dcm_rel[2, 1] - dcm_rel[1, 2], dcm_rel[0, 2] - dcm_rel[2, 0], dcm_rel[1, 0] - dcm_rel[0, 1]]
    )

    # Compute the sine and cosine of the relative rotation angle
    sin_ang = np.linalg.norm(axis_vector) / 2
    cos_ang = (np.trace(dcm_rel) - 1) / 2

    # Clamp round-off in the cosine
    # DIV: f94986686987cbb5233341
    cos_ang = np.fmax(np.fmin(cos_ang, 1.0), -1.0)

    # Compare the geodesic distance on SO(3)
    answer = bool(np.arctan2(sin_ang, cos_ang) <= tol)

    return answer


def _grumble(
    eulers_a: np.ndarray,
    eulers_b: np.ndarray,
    tol: int | float | np.integer | np.floating | np.ndarray,
) -> None:
    """Consistency enforcement for euler_equiv inputs."""

    # eulers_a must be a real finite numeric vector with three elements
    if not _is_finite_real_triplet(eulers_a):
        raise ValueError('eulers_a must be a real finite vector with three elements.')

    # eulers_b must be a real finite numeric vector with three elements
    if not _is_finite_real_triplet(eulers_b):
        raise ValueError('eulers_b must be a real finite vector with three elements.')

    # tol must be a real numeric scalar, and a size-one array counts as one
    if not isinstance(tol, (int, float, np.integer, np.floating, np.ndarray)):
        raise ValueError('tol must be a non-negative real finite scalar.')
    tol_array = np.asarray(tol)
    if (not _is_real_numeric(tol_array)) or (tol_array.size != 1):
        raise ValueError('tol must be a non-negative real finite scalar.')

    # The finiteness and sign clauses are reached only once the element count
    # is known to be one
    tol_value = tol_array.ravel()[0]
    if (not np.isfinite(tol_value)) or (tol_value < 0):
        raise ValueError('tol must be a non-negative real finite scalar.')


def _is_finite_real_triplet(value: object) -> bool:
    """True for a finite real 3-vector, the only angle set the grumble accepts.

    A vector here is an array of zero or one dimensions, or a
    two-dimensional array with a singleton dimension.

    DIV: 7d4ef657d07272718da99e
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
