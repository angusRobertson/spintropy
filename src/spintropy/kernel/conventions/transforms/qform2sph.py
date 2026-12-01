"""
Returns the spherical harmonic expansion coefficients of
a quadratic form.

Returns the spherical harmonic expansion coefficients of the
following quadratic form:

    [x y z] @ A @ [x y z].T / norm([x y z])^2 = sum(r_LM * Y_LM)

Syntax:

    r0, r1, r2 = qform2sph(A)

Parameters:

    A - a symmetric real 3x3 matrix

Outputs:

    r0 - coefficient for zero rank spherical harmonic

    r1 - coefficients for first rank spherical harmonics
         (3-element array, in the order of decreasing m
         index of Ylm)

    r2 - coefficients for second rank spherical harmonics
         (5-element array, in the order of decreasing m
         index of Ylm)

Translated from qform2sph.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    e.suturina@bath.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=qform2sph.m

"""

from __future__ import annotations

import numpy as np


def qform2sph(A: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Returns the spherical harmonic expansion coefficients of a
    quadratic form defined by a symmetric 3x3 matrix."""

    # Check consistency
    _grumble(A)

    # Ensure numpy array
    A = np.asarray(A, dtype=float)

    # Zeroth rank
    r0 = (2 / 3) * np.sqrt(np.pi) * np.trace(A)

    # First rank from 1 to -1
    r1 = np.array([0.0, 0.0, 0.0])

    # Second rank from 2 to -2
    r2 = np.zeros(5, dtype=complex)
    r2[0] = +np.sqrt(2 * np.pi / 15) * (A[0, 0] - A[1, 1] - 1j * (A[0, 1] + A[1, 0]))
    r2[1] = -np.sqrt(2 * np.pi / 15) * (A[0, 2] + A[2, 0] - 1j * (A[1, 2] + A[2, 1]))
    r2[2] = -(2 / 3) * np.sqrt(np.pi / 5) * (-2 * A[2, 2] + A[1, 1] + A[0, 0])
    r2[3] = +np.sqrt(2 * np.pi / 15) * (A[0, 2] + A[2, 0] + 1j * (A[1, 2] + A[2, 1]))
    r2[4] = +np.sqrt(2 * np.pi / 15) * (A[0, 0] - A[1, 1] + 1j * (A[0, 1] + A[1, 0]))

    return r0, r1, r2


def _grumble(A: np.ndarray) -> None:
    """Input validation for qform2sph."""

    # Must be a numpy array
    A_arr = np.asarray(A)

    # Must be numeric
    if not np.issubdtype(A_arr.dtype, np.number):
        raise ValueError('A must be a real symmetric 3x3 matrix.')

    # Must be 3x3
    if A_arr.shape != (3, 3):
        raise ValueError('A must be a real symmetric 3x3 matrix.')

    # Must be real
    if np.any(np.iscomplex(A_arr)):
        raise ValueError('A must be a real symmetric 3x3 matrix.')

    # Must be symmetric
    if not np.allclose(A_arr, A_arr.T, atol=1e-12):
        raise ValueError('A must be a real symmetric 3x3 matrix.')
