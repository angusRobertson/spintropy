"""
Normalized Gaussian function in magnetic resonance
notation.

Syntax:

    y = gaussfun(x, fwhm)

Parameters:

    x    - argument values, a real array of any dimension

    fwhm - full width at half-maximum

Outputs:

    y    - function values at the points specified in x

Translated from gaussfun.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=gaussfun.m

"""

from __future__ import annotations

import numpy as np

from spintropy import isnumeric


def gaussfun(
    x: np.ndarray,
    fwhm: int | float | np.integer | np.floating,
) -> np.ndarray:
    """Returns normalized Gaussian function values."""

    # Check consistency
    _grumble(x, fwhm)

    # Ensure numpy array
    x = np.asarray(x, dtype=float)

    # Reduce the width to a scalar, since it may arrive as a size-one array
    fwhm = np.asarray(fwhm).item()

    # Compute standard deviation
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))

    # Compute the Gaussian
    y = (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-(x**2) / (2 * sigma**2))

    return y


def _grumble(
    x: np.ndarray,
    fwhm: int | float | np.integer | np.floating,
) -> None:
    """Input validation for gaussfun."""

    x = np.asarray(x)
    if not np.issubdtype(x.dtype, np.number) or not np.all(np.isreal(x)):
        raise ValueError('x must be an array of real numbers.')

    if not isnumeric(fwhm) or not np.isrealobj(fwhm) or np.size(fwhm) != 1 or np.asarray(fwhm).ravel()[0] <= 0:
        raise ValueError('fwhm must be a positive real number.')


# Fifty years ago the back streets of Leningrad
# have taught me one lesson: when a fight is un-
# avoidable, punch first.
#
# Vladimir Putin
