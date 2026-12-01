"""
Logarithm of the factorial function. Avoids complications with
factorials of large numbers overflowing 64-bit numbers. Syntax:

    lf = logfactorial(n)

Parameters:

    n  - non-negative integer number (scalar or array)

Outputs:

    lf - logarithm of the factorial of n

Notes: double precision overflow is a persistent problem with
       Clebsch-Gordan coefficients and other objects that in-
       volve factorials.

Translated from logfactorial.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=logfactorial.m

"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln


def logfactorial(n: int | np.ndarray) -> float | np.ndarray:
    """Computes log(n!) using gammaln to avoid overflow.

    Parameters
    ----------
    n : int or np.ndarray
        Non-negative integer(s).

    Returns
    -------
    lf : float or np.ndarray
        log(n!) = gammaln(n+1).
    """

    # Check consistency
    _grumble(n)

    # Use the built-in log(gamma(n)) function
    lf = gammaln(np.asarray(n, dtype=float) + 1)

    return lf


def _grumble(n: int | np.ndarray) -> None:
    """Consistency enforcement for logfactorial."""
    n_arr = np.asarray(n)
    if not np.isrealobj(n_arr):
        raise ValueError('elements of n must be non-negative integers.')
    if np.any(n_arr < 0) or not np.all(np.isfinite(n_arr)) or np.any(n_arr != np.floor(n_arr)):
        raise ValueError('elements of n must be non-negative integers.')
