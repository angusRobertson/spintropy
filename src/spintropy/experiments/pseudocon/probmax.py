"""
Finds the maximum point of a 3D probability density in a cube. Syntax:

    x, y, z = probmax(probden, ranges)

Parameters:

    probden  - probability density cube with dimensions ordered as [X, Y, Z]

    ranges   - six-element vector giving axis extents as
               [xmin, xmax, ymin, ymax, zmin, zmax]

Outputs:

    x, y, z  - maximum point coordinates

Translated from probmax.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=probmax.m

"""

from __future__ import annotations

import numpy as np

from spintropy import mlinspace


def probmax(probden: np.ndarray, ranges: np.ndarray) -> tuple[float, float, float]:
    """Finds the maximum point of a 3D probability density cube.

    Parameters
    ----------
    probden : np.ndarray
        Probability density cube with dimensions ordered as [X, Y, Z].
    ranges : np.ndarray
        Six-element array [xmin, xmax, ymin, ymax, zmin, zmax].

    Returns
    -------
    x : float
        X-coordinate of the maximum.
    y : float
        Y-coordinate of the maximum.
    z : float
        Z-coordinate of the maximum.
    """

    # Check consistency
    _grumble(probden, ranges)

    # Get coordinate arrays
    X, Y, Z = np.meshgrid(
        mlinspace(ranges[0], ranges[1], probden.shape[0]),
        mlinspace(ranges[2], ranges[3], probden.shape[1]),
        mlinspace(ranges[4], ranges[5], probden.shape[2]),
        indexing='ij',
    )

    # Flatten the density in column-major order
    flat_density = probden.ravel(order='F')

    # Get the max: first in column-major order, NaN never a candidate, index 0 when all are NaN
    candidates = np.flatnonzero(~np.isnan(flat_density))
    if candidates.size == 0:
        index = 0
    else:
        index = int(candidates[np.argmax(flat_density[candidates])])

    # Get maximum coordinates
    x = float(X.ravel(order='F')[index])
    y = float(Y.ravel(order='F')[index])
    z = float(Z.ravel(order='F')[index])

    return x, y, z


def _grumble(probden: np.ndarray, ranges: np.ndarray) -> None:
    """Consistency enforcement for probmax."""
    if (not np.isrealobj(ranges)) or (np.size(ranges) != 6):
        raise ValueError('ranges must be a real vector with six elements.')
    if (ranges[0] >= ranges[1]) or (ranges[2] >= ranges[3]) or (ranges[4] >= ranges[5]):
        raise ValueError('ranges array should have xmin<xmax, ymin<ymax and zmin<zmax.')
    if (not np.isrealobj(probden)) or (probden.ndim != 3):
        raise ValueError('probden must be a three-dimensional array of real numbers.')
