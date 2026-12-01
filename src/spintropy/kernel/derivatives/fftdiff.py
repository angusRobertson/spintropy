"""
Spectral differentiation kernel.

Syntax:

    kern = fftdiff(order, npoints, dx)

Parameters:

    order   - order of the derivative

    npoints - number of points in the grid

    dx      - grid step length

Output:

    kern - a vector that is to be used for accurate
           numerical differentiation of periodic real
           signals in the following way:

            derivative = np.real(np.fft.ifft(np.fft.fft(signal) * kern))

Note: periodic boundary conditions.

Translated from fftdiff.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=fftdiff.m

"""

from __future__ import annotations

import numpy as np


def fftdiff(
    order: int,
    npoints: int,
    dx: int | float | np.integer | np.floating,
) -> np.ndarray:
    """Returns spectral differentiation kernel."""

    # Check consistency
    _grumble(order, npoints, dx)

    # Adapt to the point count
    if npoints % 2 == 1:
        # Kernel for odd point counts
        freqs = np.arange((1 - npoints) / 2, npoints / 2 + 0.5)
        kern = np.fft.ifftshift((2j * np.pi * freqs / (npoints * dx)) ** order)

    elif npoints % 2 == 0:
        # Kernel for even point counts
        freqs = np.arange(-npoints / 2, (npoints - 1) / 2 + 0.5)
        kern = np.fft.ifftshift((2j * np.pi * freqs / (npoints * dx)) ** order)

    else:
        # Complain and bomb out
        raise ValueError('npoints parameter must be an integer.')

    return kern


def _grumble(
    order: int,
    npoints: int,
    dx: int | float | np.integer | np.floating,
) -> None:
    """Input validation for fftdiff."""

    if not np.isscalar(order) or not np.isreal(order) or order < 1 or order != int(order):
        raise ValueError('order must be a non-negative real integer.')

    if not np.isscalar(npoints) or not np.isreal(npoints) or npoints < 1 or npoints != int(npoints):
        raise ValueError('npoints must be a non-negative real integer.')

    if not np.isscalar(dx) or not np.isreal(dx) or dx <= 0:
        raise ValueError('dx must be a positive real number.')


# A few people laughed, a few people cried, most people were silent. I re-
# membered the line from the Hindu scripture, the Bhagavad-Gita; Vishnu is
# trying to persuade the Prince that he should do his duty and, to impress
# him, takes on his multi-armed form and says, 'Now I am become Death, the
# destroyer of worlds.' I suppose we all thought that, one way or another.
#
# J. Robert Oppenheimer, about the first atomic detonation
