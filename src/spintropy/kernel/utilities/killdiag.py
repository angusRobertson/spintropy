"""
Zeroes out the diagonal of a 2D spectrum using the brush
with the specified dimensions. Syntax:

    spec = killdiag(spec, brush_dim)

Parameters:

    spec      - 2D matrix representing a spectrum

    brush_dim - the width of the band to zero out
                around the diagonal, points

Outputs:

    spec      - 2D matrix representing a spectrum

Translated from killdiag.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=killdiag.m

"""

from __future__ import annotations

import numpy as np


def killdiag(spec: np.ndarray, brush_dim: int) -> np.ndarray:
    """Zeroes out the diagonal band of a 2D spectrum.

    Parameters
    ----------
    spec : np.ndarray
        2D matrix representing a spectrum.
    brush_dim : int
        Width of the band to zero around the diagonal.

    Returns
    -------
    np.ndarray
        Spectrum with diagonal band zeroed.
    """

    # Check consistency
    _grumble(spec, brush_dim)

    spec = np.array(spec, copy=True)
    nrows, ncols = spec.shape

    # Loop over the column index
    for n in range(1, ncols + 1):
        # Find the row index
        k = n * nrows / ncols

        # Find the row index extents
        k_lo = _round_half_away(k - (brush_dim - 1) / 2)
        k_hi = _round_half_away(k + (brush_dim - 1) / 2)

        # Avoid array boundaries, and rebase the row indices to zero
        k_indices = np.arange(k_lo, k_hi + 1) - 1
        k_indices = k_indices[(k_indices >= 0) & (k_indices < nrows)]

        # Zero the elements
        spec[k_indices, n - 1] = 0

    return spec


def _round_half_away(value: float) -> int:
    """Round half away from zero, the way MATLAB round() does."""

    magnitude = abs(value)
    floor_part = np.floor(magnitude)
    if magnitude - floor_part == 0.5:
        magnitude = floor_part + 1.0
    else:
        magnitude = np.round(magnitude)

    return int(np.copysign(magnitude, value))


def _grumble(spec: np.ndarray, brush_dim: int) -> None:
    """Consistency enforcement for killdiag inputs."""
    if not isinstance(spec, np.ndarray) or spec.ndim != 2:
        raise ValueError('spec must be a matrix.')
    if not np.issubdtype(spec.dtype, np.number):
        raise ValueError('spec must be a matrix.')
    if (
        not isinstance(brush_dim, (int, float, np.integer, np.floating))
        or not np.isreal(brush_dim)
        or brush_dim < 1
        or brush_dim != int(brush_dim)
    ):
        raise ValueError('brush_dim must be a positive real integer.')
    if np.any(np.array(spec.shape) < brush_dim):
        raise ValueError('the brush cannot be wider than the spectrum.')
