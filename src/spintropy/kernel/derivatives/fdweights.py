"""
Calculates finite difference weights for numerical derivatives,
including order 0, which amounts to interpolation.

Syntax:

    w = fdweights(target_point, grid_points, max_order)

Parameters:

    target_point - the point at which the derivative
                   is required

    grid_points  - the points at which the function
                   is given

    max_order    - maximum derivative order

Outputs:

    w            - finite difference coefficient array
                   with the coefficients for the succes-
                   sive derivatives in rows

Translated from fdweights.m

MATLAB implementation author(s):

    fornberg@colorado.edu
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=fdweights.m

"""

from __future__ import annotations

import numpy as np


def fdweights(
    target_point: int | float | np.integer | np.floating,
    grid_points: np.ndarray,
    max_order: int,
) -> np.ndarray:
    """Calculates finite difference weights for numerical derivatives."""

    # Check consistency
    _grumble(target_point, grid_points, max_order)

    # The grumble admits a whole-number float, but array extents need an integer
    max_order = int(max_order)

    # Ensure grid_points is a numpy array
    grid_points = np.asarray(grid_points, dtype=float)

    # Compute the weights
    n = len(grid_points)
    w = np.zeros((max_order + 1, n))
    w1 = 1.0
    w4 = grid_points[0] - target_point
    w[0, 0] = 1.0

    for i in range(1, n):
        mn = min(i + 1, max_order + 1)
        w2 = 1.0
        w5 = w4
        w4 = grid_points[i] - target_point

        for j in range(i):
            w3 = grid_points[i] - grid_points[j]
            w2 = w2 * w3

            if j == (i - 1):
                # Rows 1..mn-1 (0-indexed) of column i
                indices = np.arange(1, mn)
                w[1:mn, i] = w1 * (indices * w[0 : mn - 1, i - 1] - w5 * w[1:mn, i - 1]) / w2
                w[0, i] = -w1 * w5 * w[0, i - 1] / w2

            indices = np.arange(1, mn)
            w[1:mn, j] = (w4 * w[1:mn, j] - indices * w[0 : mn - 1, j]) / w3
            w[0, j] = w4 * w[0, j] / w3

        w1 = w2

    return w


def _grumble(
    target_point: int | float | np.integer | np.floating,
    grid_points: np.ndarray,
    max_order: int,
) -> None:
    """Input validation for fdweights."""

    grid_points = np.asarray(grid_points)

    if not (np.isscalar(target_point) and np.isreal(target_point)):
        raise ValueError('all input arguments must be numeric and real.')

    if not np.all(np.isreal(grid_points)):
        raise ValueError('all input arguments must be numeric and real.')

    if not np.isreal(max_order):
        raise ValueError('all input arguments must be numeric and real.')

    if np.ndim(target_point) != 0:
        raise ValueError('target_point must be a scalar.')

    if grid_points.ndim != 1:
        raise ValueError('grid_points must be a vector.')

    if target_point > np.max(grid_points) or target_point < np.min(grid_points):
        raise ValueError('the target point should be inside the grid.')

    if not np.all(np.diff(grid_points) >= 0):
        raise ValueError('grid_points array must be sorted in ascending order.')

    if max_order != int(max_order):
        raise ValueError('max_order must be an integer.')

    if max_order >= len(grid_points):
        raise ValueError('max_order must be smaller than the number of grid points.')


# Conscience and cowardice are really the same things. Conscience
# is the trade name of the firm.
#
# Oscar Wilde
