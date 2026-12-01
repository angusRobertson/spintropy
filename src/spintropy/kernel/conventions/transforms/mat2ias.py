"""
Isotropic-antisymmetric-symmetric decomposition of a 3x3
real interaction matrix.

Isotropic-antisymmetric-symmetric decomposition of a 3x3 real
interaction matrix between real vectors u and v:

    u'*C*v = a*(u'*v) + d'*cross(u,v) + u'*A*v

Syntax:
    a, d, A = mat2ias(C)

Parameters:
    C - real 3x3 matrix

Outputs:
    a - scalar component

    d - antisymmetric coupling vector (length-3)

    A - symmetric coupling matrix (3x3, traceless)

Translated from mat2ias.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=mat2ias.m

"""

from __future__ import annotations

import numpy as np

from spintropy import isnumeric


def mat2ias(C: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Isotropic-antisymmetric-symmetric decomposition of a 3x3 real matrix."""

    # Check consistency
    _grumble(C)

    # Isotropic part
    a = np.trace(C) / 3

    # Antisymmetric part
    d = np.array([C[1, 2] - C[2, 1], C[2, 0] - C[0, 2], C[0, 1] - C[1, 0]]) / 2

    # Traceless symmetric part
    A = (C + C.T) / 2 - a * np.eye(3)

    return a, d, A


def _grumble(C: np.ndarray) -> None:
    """Input validation for mat2ias."""
    if not isinstance(C, np.ndarray) or not isnumeric(C):
        raise ValueError('C must be a real 3x3 matrix.')
    if not np.isrealobj(C):
        raise ValueError('C must be a real 3x3 matrix.')
    if C.ndim != 2 or C.shape[0] != 3 or C.shape[1] != 3:
        raise ValueError('C must be a real 3x3 matrix.')
