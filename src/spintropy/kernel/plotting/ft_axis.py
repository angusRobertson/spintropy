"""
Fourier transform axis ticks generator that accounts for the
periodicity and correctly folds the edge frequency.

Syntax:

    ax = ft_axis(offset, sweep, npoints)

Parameters:

    offset   - centre frequency

    sweep    - frequency range

    npoints  - number of points

Outputs:

    ax       - row vector of axis ticks

Translated from ft_axis.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ft_axis.m

"""

from __future__ import annotations

import numpy as np

from spintropy import mlinspace


def ft_axis(
    offset: int | float | np.integer | np.floating,
    sweep: int | float | np.integer | np.floating,
    npoints: int,
) -> np.ndarray:
    """Returns Fourier transform axis ticks with correct folding."""

    # Check consistency
    _grumble(offset, sweep, npoints)

    # A whole-number float passes validation and must index and size arrays as an integer
    npoints = int(npoints)

    # Axis with an extra point
    # BUG: c21557cc17c16448789cac
    ax = mlinspace(-sweep / 2, sweep / 2, npoints + 1)

    # Odd and even point counts
    if npoints % 2 == 1:
        # If odd, drop and shift
        ax = ax[1:] - (ax[1] - ax[0]) / 2 + offset

    else:
        # If even, just drop
        ax = ax[:-1] + offset

    return ax


def _grumble(
    offset: int | float | np.integer | np.floating,
    sweep: int | float | np.integer | np.floating,
    npoints: int,
) -> None:
    """Input validation for ft_axis."""

    if not np.isscalar(offset) or not np.isreal(offset):
        raise ValueError('offset must be a real scalar.')

    if not np.isscalar(sweep) or not np.isreal(sweep) or sweep <= 0:
        raise ValueError('sweep must be a positive real scalar.')

    if not np.isscalar(npoints) or not np.isreal(npoints) or npoints != int(npoints) or npoints <= 2:
        raise ValueError('npoints must be a real integer greater than 2')


# The role of a conservative thinker is to reassure the people
# that their prejudices are true.
#
# Roger Scruton
