"""
Forward linear prediction. Syntax:

    y = lpredict(x, npcoeffs, npredps)

Parameters:

    x        - input data, a 1D array

    npcoeffs - number of predictor coefficients,
               must be greater than 1

    npredps  - number of data points to predict

Outputs:

    y        - predicted points

Translated from lpredict.m

MATLAB implementation author(s):

    malcolm.lidierth@kcl.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=lpredict.m

"""

from __future__ import annotations

import numpy as np


def _lpc(x: np.ndarray, npcoeffs: int) -> np.ndarray:
    """Linear predictor coefficients via the autocorrelation method.

    Forms the linear autocorrelation of ``x`` and solves the
    Yule-Walker normal equations with the Levinson-Durbin recursion.
    Returns ``a`` of length ``npcoeffs+1`` with ``a[0] == 1`` such
    that the prediction-error filter is
    ``A(z) = 1 + a[1] z^-1 + ... + a[p] z^-p``.

    The autocorrelation is left unnormalised: a ``1/len(x)`` factor
    cancels in the Levinson ratios.
    """
    x = np.asarray(x, dtype=float).ravel()
    n = x.size

    # Autocorrelation lags 0..npcoeffs (linear, unnormalised)
    r = np.array([np.dot(x[: n - k], x[k:]) for k in range(npcoeffs + 1)])

    # Levinson-Durbin recursion
    a = np.zeros(npcoeffs + 1)
    a[0] = 1.0
    e = r[0]
    for i in range(1, npcoeffs + 1):
        k = -(r[i] + np.dot(a[1:i], r[i - 1 : 0 : -1])) / e
        a_old = a.copy()
        a[1:i] = a_old[1:i] + k * a_old[i - 1 : 0 : -1]
        a[i] = k
        e = e * (1.0 - k * k)

    return a


def _grumble(x: np.ndarray, npcoeffs: int, npredps: int) -> None:
    """Consistency enforcement."""
    if not isinstance(x, np.ndarray) or not np.isrealobj(x) or x.ndim != 1 or np.std(x, ddof=1) == 0:
        raise ValueError('x must be a real column vector with a non-zero standard deviation.')
    if not isinstance(npcoeffs, (int, np.integer)) or not np.isfinite(npcoeffs) or npcoeffs < 2 or npcoeffs > x.size:
        raise ValueError('npcoeffs must be a finite real integer from 2 to numel(x).')
    if not isinstance(npredps, (int, np.integer)) or not np.isfinite(npredps) or npredps < 1:
        raise ValueError('npredps must be a finite positive real integer.')


def lpredict(x: np.ndarray, npcoeffs: int, npredps: int) -> np.ndarray:
    """Forward linear prediction.

    Parameters
    ----------
    x : np.ndarray
        Input data, a 1D array.
    npcoeffs : int
        Number of predictor coefficients, must be greater than 1.
    npredps : int
        Number of data points to predict.

    Returns
    -------
    y : np.ndarray
        Predicted points.

    References
    ----------
    malcolm.lidierth@kcl.ac.uk
    ilya.kuprov@weizmann.ac.il
    https://spindynamics.org/wiki/index.php?title=lpredict.m
    """
    # Check consistency
    _grumble(x, npcoeffs, npredps)

    # Store and subtract the mean
    mean_x = np.mean(x)
    x = x - mean_x

    # Store and scale by stdev
    std_x = np.std(x, ddof=1)
    x = x / std_x

    # Get linear predictor coefficients
    # DIV: 697d96f0ab5c76f9c0861f
    a = _lpc(x, npcoeffs)
    lpcoeffs = -a[1:]

    # Pre-allocate output
    y = np.zeros(npredps)

    # First value only uses x
    y[0] = lpcoeffs @ x[-1 : -(npcoeffs + 1) : -1]

    # Then some x and some y
    for k in range(1, min(npcoeffs, npredps)):
        combined = np.concatenate([y[k - 1 :: -1], x[-1 : -(npcoeffs - k + 1) : -1]])
        y[k] = lpcoeffs @ combined

    # Then keep going using y
    for k in range(npcoeffs, npredps):
        stop = k - npcoeffs - 1 if k - npcoeffs - 1 >= 0 else None
        y[k] = lpcoeffs @ y[k - 1 : stop : -1]

    # Scale and shift back
    y = std_x * y
    y = y + mean_x

    return y
