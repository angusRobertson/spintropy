"""
Roughly averages an interaction tensor with respect
to the rotation around a user-specified axis.

Syntax:

    A = axis_tsymm(T, a)

Parameters:

    T - 3x3 real interaction tensor (ndarray)

    a - 3x1 real vector specifying the rotation axis (ndarray)

Outputs:

    A - 3x3 real interaction tensor (ndarray)

Translated from axis_tsymm.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=axis_tsymm.m

"""

from __future__ import annotations

import numpy as np

from spintropy import anax2dcm, isnumeric


def axis_tsymm(T: np.ndarray, a: list | np.ndarray) -> np.ndarray:
    """Roughly averages an interaction tensor with respect to the
    rotation around a user-specified axis."""

    # Check consistency
    _grumble(T, a)

    # Preallocate average
    A = np.zeros((3, 3))

    # Loop over the full rotation
    for n in range(1, 361):
        R = anax2dcm(a, np.pi * n / 180)
        A = A + R @ T @ R.T

    # Compute the average
    A = A / 360

    return A


def _grumble(T: np.ndarray, a: list | np.ndarray) -> None:
    """Input validation for axis_tsymm."""
    a_arr = np.asarray(a)
    if not isinstance(a, (list, tuple, np.ndarray)) or not isnumeric(a) or not np.isrealobj(a_arr) or a_arr.size != 3:
        raise ValueError('a must be a real 3x1 vector.')
    if np.linalg.norm(np.ravel(a_arr)) == 0:
        raise ValueError('a must be non-zero.')
    if not isinstance(T, np.ndarray) or not isnumeric(T) or not np.isrealobj(T) or T.shape != (3, 3):
        raise ValueError('T must be a real 3x3 matrix.')
