"""
Area of the curvilinear triangle on the unit sphere defined
by the vertex coordinates supplied. Syntax:

                 S = sphtarea(r1, r2, r3, sflag='unsigned')

Parameters:

  r1, r2, r3 - three-element unit vectors with Cartesian
               coordinates of triangle vertices

     sflag   - 'signed' would take into account surface
               normal direction, 'unsigned' (default)
               would always return a positive area

Outputs:

         S   - spherical triangle surface area

Translated from sphtarea.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=sphtarea.m

"""

from __future__ import annotations

import numpy as np
from spintropy import arclength, isnumeric


def sphtarea(r1: np.ndarray, r2: np.ndarray, r3: np.ndarray, sflag: str = 'unsigned') -> float:
    """Area of a curvilinear triangle on the unit sphere.

    Parameters
    ----------
    r1 : numpy.ndarray
        Three-element unit vector, first vertex.

    r2 : numpy.ndarray
        Three-element unit vector, second vertex.

    r3 : numpy.ndarray
        Three-element unit vector, third vertex.

    sflag : str, optional
        'signed' to take into account surface normal direction,
        'unsigned' (default) for positive area only.

    Returns
    -------
    S : float
        Spherical triangle surface area.
    """

    # Check consistency
    _grumble(r1, r2, r3, sflag)

    # Stretch the vectors
    r1 = np.asarray(np.real(r1), dtype=float).ravel()
    r2 = np.asarray(np.real(r2), dtype=float).ravel()
    r3 = np.asarray(np.real(r3), dtype=float).ravel()

    # Get signed area
    det_val = np.linalg.det(np.column_stack([r1, r2, r3]))
    S = 2 * np.arctan2(det_val, np.dot(r1, r2) + np.dot(r2, r3) + np.dot(r3, r1) + 1)

    # Kill the sign if appropriate
    if sflag == 'unsigned':
        S = abs(S)

    return S


def _grumble(r1: np.ndarray, r2: np.ndarray, r3: np.ndarray, sflag: str) -> None:
    """Consistency enforcement for sphtarea inputs."""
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
    if arclength(r1f, r2f) > np.pi / 2 or arclength(r2f, r3f) > np.pi / 2 or arclength(r3f, r1f) > np.pi / 2:
        raise ValueError('triangle arc lengths cannot exceed pi/2.')
    if not isinstance(sflag, str) or sflag not in ('signed', 'unsigned'):
        raise ValueError("sflag must be 'signed' or 'unsigned'.")
