"""
Converts a directional cosine matrix into second-rank
Wigner function matrix.

Syntax:

    D = dcm2wigner(dcm)

Parameters:

    dcm     - directional cosine matrix (3x3 real ndarray)

Outputs:

    D       - matrix of second rank Wigner D functions (5x5 complex
              ndarray). Rows and columns are sorted by descending
              ranks:

                        [D( 2,2)  ...  D( 2,-2)
                           ...    ...    ...
                         D(-2,2)  ...  D(-2,-2)]

Notes: the resulting Wigner matrix is to be used as v = W @ v, where
       v is a column vector of irreducible spherical tensor coefficients
       in the following order: T(2,2), T(2,1), T(2,0), T(2,-1), T(2,-2).

Translated from dcm2wigner.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=dcm2wigner.m

"""

from __future__ import annotations

import warnings
import numpy as np

from spintropy import isnumeric


def dcm2wigner(dcm: np.ndarray) -> np.ndarray:
    """Converts a directional cosine matrix into second-rank Wigner
    function matrix."""

    # Check consistency
    _grumble(dcm)

    # Compute A and B coefficients
    A = np.sqrt(0.5 * (+dcm[0, 0] + 1j * dcm[0, 1] - 1j * dcm[1, 0] + dcm[1, 1]))
    B = np.sqrt(0.5 * (-dcm[0, 0] + 1j * dcm[0, 1] + 1j * dcm[1, 0] + dcm[1, 1]))

    # Shorthand for conjugates
    Ac = np.conj(A)
    Bc = np.conj(B)

    # Verify amplitudes
    if (abs(A * Ac - 0.5 * (1 + dcm[2, 2])) + abs(B * Bc - 0.5 * (1 - dcm[2, 2]))) > 1e-6:
        raise RuntimeError('DCM does not pass self-consistency check on amplitudes.')

    # Verify phases
    if (abs(A * B + 0.5 * (dcm[0, 2] - 1j * dcm[1, 2])) + abs(A * Bc - 0.5 * (dcm[2, 0] + 1j * dcm[2, 1]))) > 1e-6:
        A = -A
        Ac = np.conj(A)
    if (abs(A * B + 0.5 * (dcm[0, 2] - 1j * dcm[1, 2])) + abs(A * Bc - 0.5 * (dcm[2, 0] + 1j * dcm[2, 1]))) > 1e-6:
        raise RuntimeError('DCM does not pass self-consistency check on phases.')

    # Compute Wigner matrix
    Z = A * Ac - B * Bc
    s6 = np.sqrt(6)
    D = np.array(
        [
            [A**4, 2 * A**3 * B, s6 * A**2 * B**2, 2 * A * B**3, B**4],
            [-2 * A**3 * Bc, A**2 * (2 * Z - 1), s6 * A * B * Z, B**2 * (2 * Z + 1), 2 * Ac * B**3],
            [s6 * A**2 * Bc**2, -s6 * A * Bc * Z, 0.5 * (3 * Z**2 - 1), s6 * Ac * B * Z, s6 * Ac**2 * B**2],
            [-2 * A * Bc**3, Bc**2 * (2 * Z + 1), -s6 * Ac * Bc * Z, Ac**2 * (2 * Z - 1), 2 * Ac**3 * B],
            [Bc**4, -2 * Ac * Bc**3, s6 * Ac**2 * Bc**2, -2 * Ac**3 * Bc, Ac**4],
        ]
    )

    return D


def _grumble(dcm: np.ndarray) -> None:
    """Input validation for dcm2wigner."""
    if not isinstance(dcm, np.ndarray) or not isnumeric(dcm):
        raise ValueError('DCM must be a real 3x3 matrix.')
    if not np.isrealobj(dcm):
        raise ValueError('DCM must be a real 3x3 matrix.')
    if dcm.shape != (3, 3):
        raise ValueError('DCM must be a real 3x3 matrix.')
    if np.linalg.norm(dcm.T @ dcm - np.eye(3), ord=1) > 1e-2:
        raise ValueError('DCM is not orthogonal to 1e-2 tolerance, cannot proceed with conversion.')
    if np.linalg.norm(dcm.T @ dcm - np.eye(3), ord=1) > 1e-6:
        warnings.warn('DCM is not orthogonal to 1e-6 tolerance - conversion accuracy not guaranteed.')
    if abs(np.linalg.det(dcm) - 1) > 1e-2:
        raise ValueError('DCM determinant is not unit to 1e-2 tolerance, cannot proceed with conversion.')
    if abs(np.linalg.det(dcm) - 1) > 1e-6:
        warnings.warn('DCM determinant is not unit to 1e-6 tolerance - conversion accuracy not guaranteed.')
