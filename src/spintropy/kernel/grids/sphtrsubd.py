"""
Spherical triangle subdivision. Returns the midpoints of
the sides of a spherical triangle specified by the unit
vectors supplied. Syntax:

            r12, r23, r31 = sphtrsubd(r1, r2, r3)

Parameters:

  r1, r2, r3    - three-element unit vectors with Cartesian
                  coordinates of triangle vertices

Outputs:

  r12, r23, r31 - three-element unit vectors with Cartesian
                  coordinates of triangle arc midpoints

Translated from sphtrsubd.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=sphtrsubd.m

"""

from __future__ import annotations

import numpy as np
from spintropy import arclength, isnumeric, sphtarea


def sphtrsubd(r1: np.ndarray, r2: np.ndarray, r3: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Midpoints of sides of a spherical triangle.

    Parameters
    ----------
    r1 : numpy.ndarray
        Three-element unit vector, first vertex.

    r2 : numpy.ndarray
        Three-element unit vector, second vertex.

    r3 : numpy.ndarray
        Three-element unit vector, third vertex.

    Returns
    -------
    r12 : numpy.ndarray
        Midpoint of arc from r1 to r2.

    r23 : numpy.ndarray
        Midpoint of arc from r2 to r3.

    r31 : numpy.ndarray
        Midpoint of arc from r3 to r1.
    """

    # Check consistency
    _grumble(r1, r2, r3)

    # Convert to flat arrays
    r1 = np.asarray(np.real(r1), dtype=float).ravel()
    r2 = np.asarray(np.real(r2), dtype=float).ravel()
    r3 = np.asarray(np.real(r3), dtype=float).ravel()

    # Not particularly hard
    r12 = r1 + r2
    r12 = r12 / np.linalg.norm(r12)
    r23 = r2 + r3
    r23 = r23 / np.linalg.norm(r23)
    r31 = r3 + r1
    r31 = r31 / np.linalg.norm(r31)

    return r12, r23, r31


def _grumble(r1: np.ndarray, r2: np.ndarray, r3: np.ndarray) -> None:
    """Consistency enforcement for sphtrsubd inputs."""
    # Test each vertex as it was passed, before any cast can drop an imaginary part
    for vertex in (r1, r2, r3):
        vertex_array = np.asarray(vertex)
        if (
            not isnumeric(vertex)
            or (np.iscomplexobj(vertex_array) and np.any(vertex_array.imag != 0))
            or vertex_array.size != 3
        ):
            raise ValueError('r1,r2,r3 must be three-element real vectors.')

    # Cast to real arrays, which loses nothing now
    r1a = np.asarray(np.real(r1), dtype=float)
    r2a = np.asarray(np.real(r2), dtype=float)
    r3a = np.asarray(np.real(r3), dtype=float)
    if (
        abs(np.linalg.norm(r1a) - 1) > np.sqrt(np.finfo(float).eps)
        or abs(np.linalg.norm(r2a) - 1) > np.sqrt(np.finfo(float).eps)
        or abs(np.linalg.norm(r3a) - 1) > np.sqrt(np.finfo(float).eps)
    ):
        raise ValueError('r1,r2,r3 must be unit vectors.')
    r1f = r1a.ravel()
    r2f = r2a.ravel()
    r3f = r3a.ravel()
    if sphtarea(r1f, r2f, r3f) > np.pi / 2:
        raise ValueError('parent triangle area cannot exceed pi/2.')
    if arclength(r1f, r2f) > np.pi / 2 or arclength(r2f, r3f) > np.pi / 2 or arclength(r3f, r1f) > np.pi / 2:
        raise ValueError('parent triangle arc lengths cannot exceed pi/2.')
