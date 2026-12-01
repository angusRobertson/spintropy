"""
Reconstruction of a 3x3 real interaction matrix from its
isotropic-antisymmetric-symmetric decomposition.

Reconstruction of a 3x3 real interaction matrix C between real
vectors u and v from its isotropic-antisymmetric-symmetric
decomposition:

    a*(u'*v) + d'*cross(u,v) + u'*A*v = u'*C*v

Syntax:
    C = ias2mat(a, d, A)

Parameters:
    a - scalar component

    d - antisymmetric coupling vector, a 3x1 column or a flat
        array of length 3

    A - symmetric coupling matrix (3x3)

Outputs:
    C - real 3x3 matrix

Translated from ias2mat.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ias2mat.m

"""

from __future__ import annotations

import numpy as np

from spintropy import isnumeric


def ias2mat(a: int | float | np.integer | np.floating, d: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Reconstructs a 3x3 matrix from its isotropic-antisymmetric-symmetric decomposition."""

    # Check consistency
    _grumble(a, d, A)

    # Read the vector as its three elements
    d = np.asarray(d).ravel()

    # Reconstruct the matrix
    C = a * np.eye(3) + np.array([[0, d[2], -d[1]], [-d[2], 0, d[0]], [d[1], -d[0], 0]]) + A

    return C


def _grumble(a: int | float | np.integer | np.floating, d: np.ndarray, A: np.ndarray) -> None:
    """Input validation for ias2mat."""
    if not isinstance(a, (int, float, np.integer, np.floating)) or not isnumeric(a):
        raise ValueError('a must be a real scalar.')
    if np.iscomplex(a):
        raise ValueError('a must be a real scalar.')
    if not isinstance(d, np.ndarray) or not isnumeric(d):
        raise ValueError('d must be a real 3x1 vector.')
    if not np.isrealobj(d):
        raise ValueError('d must be a real 3x1 vector.')
    # The vector must be a column, and a flat array stands for one
    # DIV: 75fa791bfa90f835bc78a9
    if d.size != 3 or d.shape[0] != 3:
        raise ValueError('d must be a real 3x1 vector.')
    if not isinstance(A, np.ndarray) or not isnumeric(A):
        raise ValueError('A must be a real symmetric 3x3 matrix.')
    if not np.isrealobj(A):
        raise ValueError('A must be a real symmetric 3x3 matrix.')
    if A.ndim != 2 or A.shape[0] != 3 or A.shape[1] != 3:
        raise ValueError('A must be a real symmetric 3x3 matrix.')
    if np.linalg.norm(A - A.T, 2) / max(np.linalg.norm(A, 2), 1e-300) > 1e-6:
        raise ValueError('A must be a real symmetric 3x3 matrix.')
