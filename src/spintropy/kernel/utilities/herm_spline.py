"""
Cubic Hermite spline on [0,1] interval from values and derivatives
at the interval edges. Syntax:

    y = herm_spline(f0, df0, f1, df1, x)

Parameters:

    f0  - function value(s) at the left edge, a real
          scalar or array

    df0 - function derivative(s) at the left edge,
          a real scalar or array

    f1  - function value(s) at the right edge, a real
          scalar or array

    df1 - function derivative(s) at the right edge,
          a real scalar or array

    x   - query point(s) inside [0,1] interval,
          a real scalar or array

Function values and derivatives can be scalars (in which case
the same spline is evaluated at all query points) or arrays of
the same size as x, in which case multiple splines are evalua-
ted at their corresponding query points.

Outputs:

    y   - the value of the spline(s) at the query point(s)

Translated from herm_spline.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=herm_spline.m

"""

from __future__ import annotations

import numpy as np


def herm_spline(
    f0: int | float | np.integer | np.floating | np.ndarray,
    df0: int | float | np.integer | np.floating | np.ndarray,
    f1: int | float | np.integer | np.floating | np.ndarray,
    df1: int | float | np.integer | np.floating | np.ndarray,
    x: int | float | np.integer | np.floating | np.ndarray,
) -> np.ndarray:
    """Evaluates cubic Hermite spline(s) on the [0,1] interval.

    Parameters
    ----------
    f0 : float or np.ndarray
        Function value(s) at the left edge.
    df0 : float or np.ndarray
        Function derivative(s) at the left edge.
    f1 : float or np.ndarray
        Function value(s) at the right edge.
    df1 : float or np.ndarray
        Function derivative(s) at the right edge.
    x : float or np.ndarray
        Query point(s) inside [0,1].

    Returns
    -------
    np.ndarray
        The value of the spline(s) at the query point(s).
    """

    # Check consistency
    _grumble(f0, df0, f1, df1, x)

    # Convert inputs to numpy arrays
    x = np.asarray(x, dtype=float)
    f0 = np.asarray(f0, dtype=float)
    df0 = np.asarray(df0, dtype=float)
    f1 = np.asarray(f1, dtype=float)
    df1 = np.asarray(df1, dtype=float)

    # Adapt to input: broadcast scalars, of any shape, to match x shape
    if f0.size == 1 and df0.size == 1 and f1.size == 1 and df1.size == 1:
        f0 = np.full_like(x, f0.item())
        df0 = np.full_like(x, df0.item())
        f1 = np.full_like(x, f1.item())
        df1 = np.full_like(x, df1.item())

    # Spline coefficient matrix (maps [df0, f0, df1, f1] -> [c3, c2, c1, c0])
    coeff_mat = np.array([[1, 2, 1, -2], [-2, -3, -1, 3], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)

    # Preallocate the output
    y = np.zeros_like(x)

    # Loop over the entries
    for n in range(x.size):
        # Flatten index for arrays of any dimension, zero included
        idx = np.unravel_index(n, x.shape)

        # Get spline coefficients (x^3 -> x^0)
        c = coeff_mat @ np.array([df0[idx], f0[idx], df1[idx], f1[idx]])

        # Evaluate at the query point
        xn = x[idx]
        y[idx] = c[0] * xn**3 + c[1] * xn**2 + c[2] * xn + c[3]

    return y


def _grumble(
    f0: int | float | np.integer | np.floating | np.ndarray,
    df0: int | float | np.integer | np.floating | np.ndarray,
    f1: int | float | np.integer | np.floating | np.ndarray,
    df1: int | float | np.integer | np.floating | np.ndarray,
    x: int | float | np.integer | np.floating | np.ndarray,
) -> None:
    """Consistency enforcement for herm_spline inputs."""
    for name, val in [('f0', f0), ('df0', df0), ('f1', f1), ('df1', df1), ('x', x)]:
        arr = np.asarray(val)
        if not np.issubdtype(arr.dtype, np.number):
            raise ValueError('all inputs must be numeric, real, and finite.')
        if np.issubdtype(arr.dtype, np.complexfloating):
            raise ValueError('all inputs must be numeric, real, and finite.')
        if not np.all(np.isfinite(arr)):
            raise ValueError('all inputs must be numeric, real, and finite.')

    x_arr = np.asarray(x)
    for name, val in [('f0', f0), ('df0', df0), ('f1', f1), ('df1', df1)]:
        arr = np.asarray(val)
        if arr.size != 1 and arr.shape != x_arr.shape:
            raise ValueError('f0,f1,df0,df1 arrays must either be scalars, or have the same size as x.')
