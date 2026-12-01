"""
Discrete cosine transform algorithm for Chebyshev expansion
coefficients of the user-specified scalar function. Syntax:

    c = cheb_coeff(f, a, b, n)

Parameters:

    f - callable, must be vectorised (accepts numpy arrays)

    a - left edge of the expansion interval

    b - right edge of the expansion interval

    n - number of Chebyshev polynomials in
        the expansion

Outputs:

    c - a vector of expansion coefficients

Translated from cheb_coeff.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=cheb_coeff.m

"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.fft import dct


def cheb_coeff(
    f: Callable[..., Any], a: int | float | np.integer | np.floating, b: int | float | np.integer | np.floating, n: int
) -> np.ndarray:
    """Chebyshev expansion coefficients via discrete cosine transform.

    Parameters
    ----------
    f : callable
        A vectorised function handle accepting numpy arrays.

    a : float
        Left edge of the expansion interval.

    b : float
        Right edge of the expansion interval.

    n : int
        Number of Chebyshev polynomials in the expansion.

    Returns
    -------
    c : np.ndarray
        A 1D array of expansion coefficients.
    """

    # Check consistency
    _grumble(f, a, b, n)

    # [-1,+1] query points
    x = np.cos(((np.arange(1, n + 1)) * 2 - 1) * np.pi / (2 * n))

    # Scaled query points
    x = 0.5 * (a + x * (b - a) + b)

    # Expansion coefficients, from the orthonormal type-II DCT
    c = dct(f(x), type=2, norm='ortho') / np.sqrt(n)
    c[1:n] = c[1:n] * np.sqrt(2)

    return c


def _grumble(
    f: Callable[..., Any], a: int | float | np.integer | np.floating, b: int | float | np.integer | np.floating, n: int
) -> None:
    """Consistency enforcement for cheb_coeff inputs."""

    if not callable(f):
        raise ValueError('f must be a function handle.')

    if (
        not isinstance(a, (int, float, np.integer, np.floating))
        or not np.isreal(a)
        or not isinstance(b, (int, float, np.integer, np.floating))
        or not np.isreal(b)
        or a >= b
    ):
        raise ValueError('a and b must be real scalars such that a < b.')

    if not isinstance(n, (int, np.integer)) or not np.isreal(n) or n % 1 != 0 or n < 1:
        raise ValueError('n must be a positive real integer.')


# Overheard in the Old Parsonage:
#
# Person A, horrified: "You would *do* that?!"
# Person B: "As a human, no. As a chemist..." [shrugs]
