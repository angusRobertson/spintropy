"""
Computes Gauss-Legendre points and weights in [a, b] interval
with accuracy order n. Syntax:

                    x, w = gaussleg(a, b, n)

Parameters:

   a - left edge of the interval

   b - right edge of the interval

   n - accuracy order, the number of points in the
       resulting grid will be n+1.

Outputs:

   x - Gauss-Legendre points

   w - Gauss-Legendre weights

Translated from gaussleg.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=gaussleg.m

"""

from __future__ import annotations

import numpy as np


def gaussleg(
    a: int | float | np.integer | np.floating, b: int | float | np.integer | np.floating, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre points and weights in [a, b].

    Parameters
    ----------
    a : float
        Left edge of the interval.

    b : float
        Right edge of the interval.

    n : int
        Accuracy order. The resulting grid will have n+1 points.

    Returns
    -------
    x : numpy.ndarray
        Gauss-Legendre points, shape (n+1,).

    w : numpy.ndarray
        Gauss-Legendre weights, shape (n+1,).
    """

    # Check consistency
    _grumble(a, b, n)

    # The grumble admits a whole-number float, but array extents need an integer
    n = int(n)

    # Initial guess for the nodes in [-1, 1]
    k = np.arange(n + 1, dtype=float)
    x = np.cos((2 * k + 1) * np.pi / (2 * n + 2)) + (0.27 / (n + 1)) * np.sin(
        np.pi * np.linspace(-1, 1, n + 1) * n / (n + 2)
    )

    # Newton-Raphson refinement
    V = np.zeros((n + 1, n + 2))
    prev_x = np.zeros_like(x)
    while np.max(np.abs(x - prev_x)) > np.finfo(float).eps:
        V[:, 0] = 1.0
        V[:, 1] = x
        for m in range(2, n + 2):
            V[:, m] = ((2 * m - 1) * x * V[:, m - 1] - (m - 1) * V[:, m - 2]) / m
        dV = (n + 2) * (V[:, n] - x * V[:, n + 1]) / (1 - x**2)
        prev_x = x.copy()
        x = x - V[:, n + 1] / dV

    # Compute the weights
    w = (b - a) / ((1 - x**2) * dV**2) * ((n + 2) / (n + 1)) ** 2

    # Map from [-1, 1] to [a, b]
    x = (a * (1 - x) + b * (1 + x)) / 2

    # Sort arguments in ascending order
    idx = np.argsort(x)
    x = x[idx]
    w = w[idx]

    return x, w


def _grumble(a: int | float | np.integer | np.floating, b: int | float | np.integer | np.floating, n: int) -> None:
    """Consistency enforcement for gaussleg inputs."""
    if not np.isscalar(a) or not np.isreal(a) or not np.isfinite(a):
        raise ValueError('a must be a finite real number.')
    if not np.isscalar(b) or not np.isreal(b) or not np.isfinite(b):
        raise ValueError('b must be a finite real number.')
    if a >= b:
        raise ValueError('a must be smaller than b.')
    if not np.isscalar(n) or not np.isreal(n) or not np.isfinite(n) or n < 1 or n != int(n):
        raise ValueError('n must be a positive real integer.')
    if n > 40:
        raise ValueError('n>40 is unreasonable - subdivide the interval.')
