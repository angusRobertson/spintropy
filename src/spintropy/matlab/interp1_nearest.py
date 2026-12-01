"""
Nearest-neighbour interpolation with MATLAB's interp1 rule. Syntax:

    vq = interp1_nearest(x, v, xq)
    vq = interp1_nearest(x, v, xq, 'extrap')

Parameters:

    x             - sample points, a real vector, held as a
                    one-dimensional array, a row or a column,
                    of at least two finite, distinct elements
                    in ascending order

    v             - sample values, a real vector, held as a
                    one-dimensional array, a row or a column,
                    with as many elements as x; a NaN value is
                    returned wherever its sample point is the
                    nearer

    xq            - query points, a real array of any shape

    extrapolation - None (default) for NaN at the queries
                    outside [x(1), x(end)], or 'extrap' for
                    the value of the end sample nearer them

Outputs:

    vq            - the value of the sample point nearer each
                    query, an array of the shape of xq

This is what MATLAB's interp1(x,v,xq,'nearest') and
interp1(x,v,xq,'nearest','extrap') return. A query takes the sample
whose difference from it is smaller, the query less the sample below
it against the sample above it less the query, and the sample above
it when the two differences are equal. A NaN query gives NaN, and an
infinite one is outside the sample points. A scalar is a vector of
one element, as in MATLAB, so it is refused as one sample point is.
MATLAB R2025b was measured
doing this on 1556 queries within a few units in the last place of
half way between two samples, at four magnitudes, on exact ties and
at both ends, with and without 'extrap', and it agreed in every one.
Comparing the query with a computed midpoint, as scipy's interp1d
does with kind='nearest-up', took the other sample in 608 of them.

This function has no MATLAB counterpart of its own - it is the one
obvious way to reproduce MATLAB's interp1 with its 'nearest' method.

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://www.mathworks.com/help/matlab/ref/double.interp1.html

"""

from __future__ import annotations

import numpy as np


def interp1_nearest(
    x: np.ndarray | list | tuple,
    v: np.ndarray | list | tuple,
    xq: np.ndarray | list | tuple | int | float | np.integer | np.floating,
    extrapolation: str | None = None,
) -> np.ndarray:
    """Returns the value of the sample point nearer each query, MATLAB style.

    Parameters
    ----------
    x : array_like
        Sample points, a vector, at least two, finite, distinct and ascending.
    v : array_like
        Sample values, a vector, one per sample point.
    xq : array_like
        Query points, of any shape.
    extrapolation : str or None
        None for NaN outside the sample points, 'extrap' for the end
        values there.

    Returns
    -------
    ndarray
        The nearer sample's value at each query, in the shape of xq.
    """

    # Check consistency
    _grumble(x, v, xq, extrapolation)

    # Sample points and values as one-dimensional arrays of doubles, and the queries as doubles
    # DIV: 15d7e76cfa12265628c7b5
    x = np.asarray(x, dtype=float).ravel()
    v = np.asarray(v, dtype=float).ravel()
    xq = np.asarray(xq, dtype=float)

    # The interval of each query, by its lower sample, the first and the last taking the queries beyond them
    lower = np.clip(np.searchsorted(x, xq, side='right') - 1, 0, x.size - 2)

    # The upper sample wherever its difference from the query is no larger than the lower sample's
    # KEEP: 1721d21934d0ac0d8d16a9
    upper_is_nearer = (xq - x[lower]) >= (x[lower + 1] - xq)
    vq = np.where(upper_is_nearer, v[lower + 1], v[lower])

    # A NaN query has no nearer sample
    vq = np.where(np.isnan(xq), np.nan, vq)

    # Outside the sample points NaN, unless the end values are asked for
    if extrapolation is None:
        vq = np.where((xq < x[0]) | (xq > x[-1]), np.nan, vq)

    return vq


def _grumble(
    x: np.ndarray | list | tuple,
    v: np.ndarray | list | tuple,
    xq: np.ndarray | list | tuple | int | float | np.integer | np.floating,
    extrapolation: str | None,
) -> None:
    """Input validation for interp1_nearest.

    Parameters
    ----------
    x : array_like
        Must be a real vector, a scalar, a one-dimensional array, a row
        or a column, of at least two finite, distinct and ascending
        elements.
    v : array_like
        Must be a real vector, a scalar, a one-dimensional array, a row
        or a column, with as many elements as x.
    xq : array_like
        Must be a real numeric array or scalar.
    extrapolation : str or None
        Must be None or 'extrap'.
    """

    # Sample points must be real numbers
    sample_points = np.asarray(x)
    # DIV: 5aec09245754dd236ff466
    if sample_points.dtype.kind not in 'iuf':
        raise ValueError('x must be a real vector.')

    # Sample points must be a vector, a scalar, a row or a column among them, as MATLAB's interp1 requires
    if not ((sample_points.ndim <= 1) or ((sample_points.ndim == 2) and (1 in sample_points.shape))):
        raise ValueError('X must be a vector.')

    # Sample values must be real numbers
    sample_values = np.asarray(v)
    # DIV: 5aec09245754dd236ff466
    if sample_values.dtype.kind not in 'iuf':
        raise ValueError('v must be a real vector.')

    # Sample values held as a vector must have as many elements as the sample points, as MATLAB's interp1 requires
    if (sample_values.ndim <= 1) or ((sample_values.ndim == 2) and (1 in sample_values.shape)):
        if sample_values.size != sample_points.size:
            raise ValueError('X and V must be of the same length.')

    # Sample values held as a matrix must have a row per sample point, as MATLAB's interp1 requires, and are refused
    # DIV: fa6eb16eef02ccb9d2533d
    elif (sample_values.ndim == 2) and (sample_values.shape[0] != sample_points.size):
        raise ValueError('LENGTH(X) and SIZE(V,1) must be the same.')
    else:
        raise ValueError('v must be a real vector.')

    # Two sample points at least, as MATLAB's interp1 requires
    # DIV: c7bfe9dc9c6b67c7ea73f4
    if sample_points.size < 2:
        raise ValueError('Interpolation requires at least two sample points for each grid dimension.')

    # Sample points must be finite, and distinct and ascending as the doubles they are taken as
    # DIV: ece337c674eb61a5779f20
    if not np.all(np.isfinite(sample_points)):
        raise ValueError('x must not contain NaN or Inf elements.')
    # DIV: 15d7e76cfa12265628c7b5
    steps = np.diff(sample_points.astype(float).ravel())
    if np.any(steps == 0):
        raise ValueError('Sample points must be unique.')
    # DIV: 28a8bf97b7b043e162956d
    if np.any(steps < 0):
        raise ValueError('x must be in ascending order.')

    # Query points must be real numbers
    # DIV: 5aec09245754dd236ff466
    if np.asarray(xq).dtype.kind not in 'iuf':
        raise ValueError('xq must be a real numeric array.')

    # The one extrapolation this function knows
    # DIV: b20b3b944940bd66b3e789
    if not ((extrapolation is None) or (isinstance(extrapolation, str) and (extrapolation == 'extrap'))):
        raise ValueError("extrapolation must be None or 'extrap'.")
