"""
Computes the dihedral angle between vectors specified by the four
sets of atomic coordinates. The atoms are assumed to be bonded as
A-B-C-D. Syntax:

    phi = dihedral(A, B, C, D)

Parameters:

    A  -  1D array of cartesian coordinates for atom A

    B  -  1D array of cartesian coordinates for atom B

    C  -  1D array of cartesian coordinates for atom C

    D  -  1D array of cartesian coordinates for atom D

Outputs:

    phi - dihedral angle, degrees

Translated from dihedral.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=dihedral.m

"""

from __future__ import annotations

import numpy as np


def dihedral(A: np.ndarray, B: np.ndarray, C: np.ndarray, D: np.ndarray) -> float:
    """Computes the dihedral angle for atoms bonded as A-B-C-D.

    Parameters
    ----------
    A : ndarray
        3-element array of cartesian coordinates for atom A.
    B : ndarray
        3-element array of cartesian coordinates for atom B.
    C : ndarray
        3-element array of cartesian coordinates for atom C.
    D : ndarray
        3-element array of cartesian coordinates for atom D.

    Returns
    -------
    phi : float
        Dihedral angle in degrees.
    """

    # Check consistency
    _grumble(A, B, C, D)

    # Ensure numpy arrays
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    C = np.asarray(C, dtype=float)
    D = np.asarray(D, dtype=float)

    # Do the math
    b1 = (B - A) / np.linalg.norm(B - A)
    b2 = (C - B) / np.linalg.norm(C - B)
    b3 = (D - C) / np.linalg.norm(D - C)
    phi = (180.0 / np.pi) * np.arctan2(
        np.dot(np.linalg.norm(b2) * b1, np.cross(b2, b3)), np.dot(np.cross(b1, b2), np.cross(b2, b3))
    )

    return phi


def _grumble(A: np.ndarray, B: np.ndarray, C: np.ndarray, D: np.ndarray) -> None:
    """Consistency enforcement for dihedral inputs."""
    for name, vec in [('A', A), ('B', B), ('C', C), ('D', D)]:
        vec = np.asarray(vec)
        if not np.isrealobj(vec) or vec.size != 3 or vec.ndim != 1:
            raise ValueError('the arguments must be 3-element arrays of real numbers.')
