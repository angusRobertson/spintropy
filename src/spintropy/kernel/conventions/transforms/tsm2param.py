"""
Attempts to convert a traceless symmetric 3x3 interaction
matrix into axiality, rhombicity and three Euler angles. The
transformation is unstable and should be avoided if at all possible:
it is always best to just publish the 3x3 matrix as recommended by
IUPAC. Syntax:

    ax, rh, angles = tsm2param(M)

Parameters:

    M    -  3x3 matrix or its five independent elements in the
            order of [Mxx, Mxy, Mxz, Myy, Myz]

Outputs:

    ax     -  axiality, Mehring order of eigenvalues

    rh     -  rhombicity, Mehring order of eigenvalues

    angles -  Euler angles (one of the eight equivalent
              sets), radians

Note: Mehring convention has Z as the largest eigenvalue, and X as
      the smallest eigenvalue, this includes signs.

Translated from tsm2param.m

MATLAB implementation author(s):

    e.suturina@bath.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=tsm2param.m

"""

from __future__ import annotations

import numpy as np
from spintropy import dcm2euler


def tsm2param(M: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Converts a traceless symmetric 3x3 matrix into axiality,
    rhombicity and Euler angles."""

    # Check consistency
    _grumble(M)

    # Ensure numpy array
    M = np.asarray(M, dtype=float)

    # Assemble the matrix if needed
    if M.size == 5:
        M = M.ravel()
        M = np.array([[M[0], M[1], M[2]], [M[1], M[3], M[4]], [M[2], M[4], -M[0] - M[3]]])

    # Diagonalise the matrix
    D_vals, V = np.linalg.eigh(M)

    # Mehring order eigenvalues
    IZ = np.argmax(D_vals)
    IX = np.argmin(D_vals)
    # DIV: 59bdaa266dac05d0a9d68b
    IY = np.setdiff1d([0, 1, 2], [IZ, IX])[0]

    # Compute the invariants
    ax = 2 * D_vals[IZ] - (D_vals[IX] + D_vals[IY])
    rh = D_vals[IY] - D_vals[IX]

    # Compute Euler angles
    V = V[:, [IX, IY, IZ]]
    angles = dcm2euler(V * np.linalg.det(V))

    return ax, rh, angles


def _grumble(M: np.ndarray) -> None:
    """Input validation for tsm2param."""
    M = np.asarray(M)
    if not np.issubdtype(M.dtype, np.number):
        raise ValueError('M must be a real numeric array.')
    # DIV: c8395b51da97d4873e6a8c
    if np.any(np.iscomplex(M)):
        raise ValueError('M must be a real numeric array.')
    if M.size != 9 and M.size != 5:
        raise ValueError('M must have either nine or five elements.')
    if M.size == 9 and (M.shape != (3, 3) or not np.array_equal(M, M.T)):
        raise ValueError('M must be symmetric.')
    if M.size == 9 and abs(np.trace(M)) > 10 * np.finfo(float).eps:
        raise ValueError('M must be traceless.')
