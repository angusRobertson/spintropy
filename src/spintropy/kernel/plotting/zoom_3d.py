"""
Zooms a 3D data cube to the fractional limits specified
by the user. Syntax:

    density, ext = zoom_3d(density, ext, zoom_ranges)

Parameters:

    density  - probability density cube with dimensions
               ordered as [X, Y, Z]

    ext      - grid extents in Angstrom, ordered as
               [xmin, xmax, ymin, ymax, zmin, zmax]

    zoom_ranges - zoom ranges along each axis as fractions,
                  ordered as [xmin, xmax, ymin, ymax, zmin, zmax],
                  e.g. [0.3, 0.6, 0.1, 0.2, 0.5, 0.8]

Outputs:

    density  - zoomed probability density cube with dimensions
               ordered as [X, Y, Z]

    ext      - updated grid extents in Angstrom, ordered as
               [xmin, xmax, ymin, ymax, zmin, zmax]

Translated from zoom_3d.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=zoom_3d.m

"""

from __future__ import annotations

import numpy as np

from spintropy import mlinspace


def zoom_3d(
    density: np.ndarray,
    ext: list | np.ndarray,
    zoom_ranges: list | np.ndarray,
) -> tuple[np.ndarray, list]:
    """
    Zoom a 3D data cube to fractional limits.

    Parameters
    ----------
    density : numpy.ndarray
        3D array of real numbers (probability density cube)
        with dimensions ordered as [X, Y, Z].

    ext : array_like
        Six-element array of grid extents in Angstrom:
        [xmin, xmax, ymin, ymax, zmin, zmax].

    zoom_ranges : array_like
        Six-element array of fractional zoom ranges:
        [xmin, xmax, ymin, ymax, zmin, zmax],
        each element between 0 and 1.

    Returns
    -------
    density : numpy.ndarray
        Zoomed 3D density array.

    ext : list
        Updated six-element list of grid extents.
    """

    # Check consistency
    _grumble(density, ext, zoom_ranges)

    # Convert to numpy arrays
    ext = np.asarray(ext, dtype=float)
    zoom_ranges = np.asarray(zoom_ranges, dtype=float)

    # Generate axis ticks
    oldxvals = mlinspace(ext[0], ext[1], density.shape[0])
    oldyvals = mlinspace(ext[2], ext[3], density.shape[1])
    oldzvals = mlinspace(ext[4], ext[5], density.shape[2])

    # Get new range indices, clamped to the cube
    xmin = max(1, int(np.floor(density.shape[0] * zoom_ranges[0]))) - 1
    ymin = max(1, int(np.floor(density.shape[1] * zoom_ranges[2]))) - 1
    zmin = max(1, int(np.floor(density.shape[2] * zoom_ranges[4]))) - 1
    xmax = min(density.shape[0], int(np.ceil(density.shape[0] * zoom_ranges[1]))) - 1
    ymax = min(density.shape[1], int(np.ceil(density.shape[1] * zoom_ranges[3]))) - 1
    zmax = min(density.shape[2], int(np.ceil(density.shape[2] * zoom_ranges[5]))) - 1

    # Extract the subcube, the upper indices included
    density = density[xmin : xmax + 1, ymin : ymax + 1, zmin : zmax + 1].copy()

    # Update the extents
    ext = [oldxvals[xmin], oldxvals[xmax], oldyvals[ymin], oldyvals[ymax], oldzvals[zmin], oldzvals[zmax]]

    return density, ext


def _grumble(
    density: np.ndarray,
    ext: list | np.ndarray,
    zoom_ranges: list | np.ndarray,
) -> None:
    """Consistency enforcement for zoom_3d inputs."""
    ext = np.asarray(ext)
    zoom_ranges = np.asarray(zoom_ranges)

    if not np.isrealobj(ext) or ext.size != 6:
        raise ValueError('ext must be a real vector with six elements.')
    if ext[0] >= ext[1] or ext[2] >= ext[3] or ext[4] >= ext[5]:
        raise ValueError('ext array should have xmin<xmax, ymin<ymax and zmin<zmax.')

    if not isinstance(density, np.ndarray) or density.ndim != 3:
        raise ValueError('density must be a three-dimensional array of real numbers.')
    if not np.isrealobj(density):
        raise ValueError('density must be a three-dimensional array of real numbers.')

    if not np.isrealobj(zoom_ranges) or zoom_ranges.size != 6:
        raise ValueError('zoom_ranges must be a real vector with six elements.')
    if zoom_ranges[0] >= zoom_ranges[1] or zoom_ranges[2] >= zoom_ranges[3] or zoom_ranges[4] >= zoom_ranges[5]:
        raise ValueError('zoom_ranges array should have xmin<xmax, ymin<ymax and zmin<zmax.')
    if np.any(zoom_ranges < 0) or np.any(zoom_ranges > 1):
        raise ValueError('all elements of zoom_ranges must be between 0 and 1.')
