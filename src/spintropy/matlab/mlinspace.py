"""
Linearly spaced vector with MATLAB's endpoint convention. Syntax:

    y = mlinspace(d1, d2, n)

Parameters:

    d1 - interval start

    d2 - interval end

    n  - number of points

Outputs:

    y  - a vector of n points running from d1 to d2

MATLAB and NumPy disagree for n == 1: MATLAB returns the END of the
interval, NumPy returns the START. For a symmetric sweep such as
linspace(-1000, 1000, 1) the two conventions differ in sign, so the
divergence is not a rounding detail. For n > 1 this function agreed
with MATLAB R2025b's linspace on every case measured: to the last bit,
or within one ulp where the span times the index overflows.
np.linspace can differ from it by rounding error in many elements.

This function has no MATLAB counterpart of its own - it is the one
obvious way to reproduce MATLAB's linspace wherever a single-point
axis is reachable.

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://www.mathworks.com/help/matlab/ref/double.linspace.html

"""

from __future__ import annotations

import numpy as np


def mlinspace(
    d1: int | float | np.integer | np.floating, d2: int | float | np.integer | np.floating, n: int
) -> np.ndarray:
    """Returns n linearly spaced points from d1 to d2, MATLAB style.

    It returns ``d2`` where ``np.linspace`` returns ``d1`` for
    ``n == 1``, as MATLAB's linspace documentation says, and can differ
    from ``np.linspace`` by rounding error elsewhere.

    Parameters
    ----------
    d1 : float
        Start of the interval.
    d2 : float
        End of the interval.
    n : int
        Number of points.

    Returns
    -------
    ndarray
        The n sample points; a single-element array holding *d2* when
        ``n == 1``, matching MATLAB's linspace.
    """

    # Check consistency
    _grumble(d1, d2, n)

    # A single point is the interval end, as in MATLAB
    n = int(np.floor(float(n)))
    if n == 1:
        return np.array([float(d2)])

    d1 = float(d1)
    d2 = float(d2)
    n1 = n - 1

    # DIV: 919a5c32788d05564c6d58
    if d1 == -d2 and n > 2:
        # Symmetric sweeps are built outwards from the centre
        y = np.arange(-n1, n1 + 1, 2, dtype=float) * (d2 / n1)
        if n1 % 2 == 0:
            y[n1 // 2] = 0.0
    elif np.isinf((d2 - d1) * (n1 - 1)) and np.isinf(d2 - d1):
        # Opposite signs overflow the intermediate, so scale each end first
        y = d1 + (d2 / n1) * np.arange(n1 + 1, dtype=float) - (d1 / n1) * np.arange(n1 + 1, dtype=float)
    elif np.isinf((d2 - d1) * (n1 - 1)):
        # The product overflows but the span does not, so divide by n1 first
        y = d1 + np.arange(n1 + 1, dtype=float) * ((d2 - d1) / n1)
    else:
        y = d1 + np.arange(n1 + 1, dtype=float) * (d2 - d1) / n1

    # The endpoints are assigned, never computed
    if y.size > 0:
        if d1 == d2:
            y[:] = d1
        else:
            y[0] = d1
            y[-1] = d2

    return y


def _grumble(d1: int | float | np.integer | np.floating, d2: int | float | np.integer | np.floating, n: int) -> None:
    """Input validation for mlinspace.

    Parameters
    ----------
    d1, d2 : float
        Interval endpoints, must be real scalars.
    n : int
        Number of points, must be an integer.
    """

    # Endpoints must be real scalars
    if not (np.isscalar(d1) and np.isreal(d1)):
        raise ValueError('d1 must be a real scalar.')
    if not (np.isscalar(d2) and np.isreal(d2)):
        raise ValueError('d2 must be a real scalar.')

    # Point count must be an integer
    if not isinstance(n, (int, np.integer)):
        raise ValueError('n must be an integer.')
