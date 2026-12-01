"""
Finds the centre of mass point of a 3D probability density
in a cube. Syntax:

    x, y, z = centroid(probden, ranges)

Parameters:

    probden  - probability density cube with dimensions
               ordered as [X, Y, Z], a 3D numpy array

    ranges   - six-element array giving axis extents
               as [xmin, xmax, ymin, ymax, zmin, zmax]

Outputs:

    x, y, z  - centre of mass coordinates

Translated from centroid.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=centroid.m

"""

from __future__ import annotations

import numpy as np


def centroid(probden: np.ndarray, ranges: np.ndarray) -> tuple[float, float, float]:
    """Finds the centre of mass point of a 3D probability density cube.

    Parameters
    ----------
    probden : np.ndarray
        Probability density cube with dimensions ordered as [X, Y, Z].
    ranges : np.ndarray
        Six-element array [xmin, xmax, ymin, ymax, zmin, zmax].

    Returns
    -------
    x : float
        Centre of mass x-coordinate.
    y : float
        Centre of mass y-coordinate.
    z : float
        Centre of mass z-coordinate.
    """

    # Check consistency
    _grumble(probden, ranges)

    # Get coordinate arrays
    X, Y, Z = np.meshgrid(
        np.linspace(ranges[0], ranges[1], probden.shape[0]),
        np.linspace(ranges[2], ranges[3], probden.shape[1]),
        np.linspace(ranges[4], ranges[5], probden.shape[2]),
        indexing='ij',
    )

    # Get the normalization (triple trapz)
    n = np.trapezoid(np.trapezoid(np.trapezoid(probden, axis=2), axis=1), axis=0)

    # Get centroid coordinates
    x = np.trapezoid(np.trapezoid(np.trapezoid(X * probden, axis=2), axis=1), axis=0) / n
    y = np.trapezoid(np.trapezoid(np.trapezoid(Y * probden, axis=2), axis=1), axis=0) / n
    z = np.trapezoid(np.trapezoid(np.trapezoid(Z * probden, axis=2), axis=1), axis=0) / n

    return float(x), float(y), float(z)


def _grumble(probden: np.ndarray, ranges: np.ndarray) -> None:
    """Consistency enforcement for centroid."""
    if (not np.isrealobj(ranges)) or (np.size(ranges) != 6):
        raise ValueError('ranges must be a real vector with six elements.')
    if (ranges[0] >= ranges[1]) or (ranges[2] >= ranges[3]) or (ranges[4] >= ranges[5]):
        raise ValueError('ranges array should have xmin<xmax, ymin<ymax and zmin<zmax.')
    if (not np.isrealobj(probden)) or (probden.ndim != 3):
        raise ValueError('probden must be a three-dimensional array of real numbers.')
