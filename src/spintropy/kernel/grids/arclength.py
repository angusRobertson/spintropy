"""
Arc length between two points on the unit sphere specified by
the unit vectors supplied. Syntax:

                    sig = arclength(r1, r2)

Parameters:

  r1, r2   - three-element unit vectors with Cartesian
             coordinates of the arc endpoints

Outputs:

  sig      - arc length

Translated from arclength.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=arclength.m

"""

from __future__ import annotations

import numpy as np


def arclength(r1: np.ndarray, r2: np.ndarray) -> float:
    """Arc length between two points on the unit sphere.

    Parameters
    ----------
    r1 : numpy.ndarray
        Three-element unit vector (Cartesian coordinates of
        the first arc endpoint).

    r2 : numpy.ndarray
        Three-element unit vector (Cartesian coordinates of
        the second arc endpoint).

    Returns
    -------
    sig : float
        Arc length between the two points.
    """

    # Check consistency
    _grumble(r1, r2)

    # Normalise the vectors
    r1 = np.asarray(r1, dtype=float).ravel()
    r2 = np.asarray(r2, dtype=float).ravel()
    r1 = r1 / np.linalg.norm(r1)
    r2 = r2 / np.linalg.norm(r2)

    # Get the arc length
    sig = np.arctan2(np.linalg.norm(np.cross(r1, r2)), np.dot(r1, r2))

    return sig


def _grumble(r1: np.ndarray, r2: np.ndarray) -> None:
    """Consistency enforcement for arclength inputs."""
    r1 = np.asarray(r1)
    r2 = np.asarray(r2)
    if not np.isrealobj(r1) or r1.size != 3 or not np.isrealobj(r2) or r2.size != 3:
        raise ValueError('r1, r2 must be three-element real vectors.')
    if abs(np.linalg.norm(r1) - 1) > np.sqrt(np.finfo(float).eps) or abs(np.linalg.norm(r2) - 1) > np.sqrt(
        np.finfo(float).eps
    ):
        raise ValueError('r1, r2 must be unit vectors.')
