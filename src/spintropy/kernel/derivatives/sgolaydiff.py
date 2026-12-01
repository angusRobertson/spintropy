"""
Savitzky-Golay differentiation of noisy sampled signals by
local least-squares polynomial fitting.

Syntax:

    dy = sgolaydiff(y, der_order, npoints, poly_order)

Parameters:

    y          - N-by-M signal matrix; rows are samples and
                 columns are independent signals

    der_order  - derivative order; order 0 returns the
                 smoothed signal

    npoints    - odd number of points in the local least-
                 squares window

    poly_order - order of the local polynomial

Outputs:

    dy         - N-by-M derivative matrix on a unit-step
                 uniform grid

Note: sgolaydiff(s, 1, 7, 3) is recommended for differentiating
      EPR spectra; use a tight integration tolerance and in-
      crease the number of field/frequency axis points.

Note: samples run down the rows. A one-dimensional y is taken
      as a single N-sample signal, and dy comes back with the
      shape of y.

Translated from sgolaydiff.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=sgolaydiff.m

"""

from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sps


def sgolaydiff(
    y: np.ndarray,
    der_order: int | float | np.integer | np.floating,
    npoints: int | float | np.integer | np.floating,
    poly_order: int | float | np.integer | np.floating,
) -> np.ndarray:
    """Savitzky-Golay differentiation of noisy sampled signals."""

    # Check consistency
    _grumble(y, der_order, npoints, poly_order)

    # Take the orders and the window length as plain integers, since each may
    # arrive as a whole-number float or a size-one array
    der_order = int(np.asarray(der_order).reshape(-1)[0])
    npoints = int(np.asarray(npoints).reshape(-1)[0])
    poly_order = int(np.asarray(poly_order).reshape(-1)[0])

    # A one-dimensional signal is a single column
    # DIV: fed3ea8421d297321d64fc
    y = np.asarray(y)
    y_mat = y if y.ndim == 2 else y.reshape(-1, 1)

    # Count the samples
    nsamps = y_mat.shape[0]
    dy = np.zeros_like(y_mat)

    # Compute sided and centred local fits
    win_half = (npoints - 1) // 2
    fac = float(math.factorial(der_order))
    for n in range(nsamps):
        # Select a local window around the current sample
        win_left = max(0, min(n - win_half, nsamps - npoints))
        win_idx = np.arange(win_left, win_left + npoints)

        # Centre and scale the local sample offsets
        loc_grid = (win_idx - n).astype(float)
        grid_scale = float(np.max(np.abs(loc_grid)))
        loc_grid = loc_grid / grid_scale

        # Build the local Vandermonde matrix
        vandermonde = np.ones((npoints, poly_order + 1))
        for k in range(1, poly_order + 1):
            vandermonde[:, k] = loc_grid**k

        # Fit the local polynomial by least squares
        # DIV: 6b737d4af2bcab4b5ed7b6
        coeff = np.linalg.lstsq(vandermonde, y_mat[win_idx, :], rcond=None)[0]

        # Extract the requested derivative at the expansion point
        dy[n, :] = fac * coeff[der_order, :] / (grid_scale**der_order)

    # Hand the derivative back with the shape of the input
    return dy.reshape(y.shape)


def _grumble(
    y: np.ndarray,
    der_order: int | float | np.integer | np.floating,
    npoints: int | float | np.integer | np.floating,
    poly_order: int | float | np.integer | np.floating,
) -> None:
    """Input validation for sgolaydiff."""

    # A sparse signal matrix is refused before coercion, because np.asarray
    # of a scipy sparse matrix is a zero-dimensional object array
    if sps.issparse(y):
        raise ValueError('y must be a non-empty dense floating-point matrix.')

    # The signal must be a non-empty floating-point array, real or complex,
    # of at most two dimensions
    # DIV: 7d52abdb3a08781e13925a
    y = np.asarray(y)
    if not np.issubdtype(y.dtype, np.inexact) or y.size == 0 or y.ndim > 2:
        raise ValueError('y must be a non-empty dense floating-point matrix.')

    # NaN and Inf are refused; isfinite tests both parts of a complex number
    if not np.all(np.isfinite(y)):
        raise ValueError('y must not contain NaN or Inf values.')

    # The derivative order must be a non-negative real integer
    der_value = _real_integer_scalar(der_order)
    if der_value is None or der_value < 0:
        raise ValueError('der_order must be a non-negative real integer.')

    # The window must be a real integer of at least three points
    npoints_value = _real_integer_scalar(npoints)
    if npoints_value is None or npoints_value < 3:
        raise ValueError('npoints must be a positive odd integer greater than two.')

    # The window must have a centre point
    if npoints_value % 2 != 1:
        raise ValueError('npoints must be an odd integer.')

    # The polynomial order must be a non-negative real integer
    poly_value = _real_integer_scalar(poly_order)
    if poly_value is None or poly_value < 0:
        raise ValueError('poly_order must be a non-negative real integer.')

    # Samples run down the rows, and a zero-dimensional array holds one of them
    nsamps = y.shape[0] if y.ndim > 0 else 1
    if nsamps < 3:
        raise ValueError('y must contain at least three sample rows.')

    # The window must fit inside the signal
    if npoints_value > nsamps:
        raise ValueError('npoints must not exceed the number of samples.')

    # The requested derivative must exist in the local polynomial
    if der_value > poly_value:
        raise ValueError('der_order must not exceed poly_order.')

    # The local fit must not be under-determined
    if poly_value >= npoints_value:
        raise ValueError('poly_order must be smaller than npoints.')


def _real_integer_scalar(value: object) -> float | None:
    """Return a real whole-number scalar as a float, None if it is not one.

    Parameters
    ----------
    value : object
        Candidate, which must be numeric, of a real dtype, of size one and
        a finite whole number.
    """

    # Numeric and real are properties of the dtype, so a boolean and a
    # complex-typed argument both fail even when the value looks acceptable
    if not isinstance(value, (int, float, np.integer, np.floating, np.ndarray)):
        return None
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.complexfloating):
        return None

    # A size-one array of any number of dimensions is a scalar
    if array.size != 1:
        return None

    # The whole-number test is on the value, and Inf and NaN both fail it
    item = array.reshape(-1)[0]
    if not np.isfinite(item) or item != int(item):
        return None

    return float(item)


# There are only two hard things in Computer Science: cache
# invalidation and naming things.
#
# Phil Karlton
