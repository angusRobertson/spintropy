"""
Azzalini's skew normal distribution. Syntax:

    p = snormpdf(x, mu, sigma, alpha)

Parameters:

    x     - an array of real numbers

    mu    - expectation value of the normal distribution

    sigma - standard deviation of the normal distribution

    alpha - skew factor, a real number

Outputs:

    p     - an array of probability densities,
            same shape as x

Translated from snormpdf.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=snormpdf.m

"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def snormpdf(
    x: np.ndarray | list[int] | list[float],
    mu: int | float | np.integer | np.floating,
    sigma: int | float | np.integer | np.floating,
    alpha: int | float | np.integer | np.floating,
) -> np.ndarray:
    """Computes Azzalini's skew normal probability density function.

    Equation 2 in http://www.jstor.org/stable/4615982

    Parameters
    ----------
    x : array_like
        Points at which to evaluate the density.
    mu : float
        Mean of the underlying normal distribution.
    sigma : float
        Standard deviation (must be positive).
    alpha : float
        Skewness parameter.

    Returns
    -------
    ndarray
        Probability density values, same shape as x.
    """

    # Check consistency
    _grumble(x, mu, sigma, alpha)

    # Convert to array
    x = np.asarray(x, dtype=float)

    # Equation 2 in http://www.jstor.org/stable/4615982
    p = 2 * norm.pdf(x, loc=mu, scale=sigma) * norm.cdf(alpha * x, loc=alpha * mu, scale=sigma)

    return p


def _grumble(
    x: np.ndarray | list[int] | list[float],
    mu: int | float | np.integer | np.floating,
    sigma: int | float | np.integer | np.floating,
    alpha: int | float | np.integer | np.floating,
) -> None:
    """Input validation for snormpdf."""

    x = np.asarray(x)
    if not np.isrealobj(x):
        raise ValueError('x must be a real numeric array.')
    if not isinstance(mu, (int, float)) or not np.isreal(mu):
        raise ValueError('mu must be a real scalar.')
    if not isinstance(sigma, (int, float)) or not np.isreal(sigma) or sigma <= 0:
        raise ValueError('sigma must be a real positive scalar.')
    if not isinstance(alpha, (int, float)) or not np.isreal(alpha):
        raise ValueError('alpha must be a real scalar.')
