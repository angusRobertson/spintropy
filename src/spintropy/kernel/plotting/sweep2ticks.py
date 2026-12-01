"""
Converts offset-sweep-npoints specification into axis ticks in Hz.
The function returns the frequency axis of the spectrum, suitable
for use in plotting functions like matplotlib's plot(). Syntax:

    axis_hz = sweep2ticks(offs, sweep, npoints)

Parameters:

    offs     - offset from carrier frequency, Hz

    sweep    - sweep width, Hz

    npoints  - number of points in the spectrum

Outputs:

    axis_hz  - a column vector of axis ticks, Hz

Translated from sweep2ticks.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=sweep2ticks.m

"""

from __future__ import annotations

import numpy as np

from spintropy import isnumeric, mlinspace


def sweep2ticks(
    offs: int | float | np.integer | np.floating, sweep: int | float | np.integer | np.floating, npoints: int
) -> np.ndarray:
    """Converts offset-sweep-npoints to a frequency axis in Hz.

    Parameters
    ----------
    offs : float
        Offset from carrier frequency in Hz.
    sweep : float
        Sweep width in Hz.
    npoints : int
        Number of points in the spectrum.

    Returns
    -------
    ndarray
        Column vector of axis ticks in Hz.
    """

    # Check consistency
    _grumble(offs, sweep, npoints)

    # Reduce the three arguments to scalars, since each may arrive as a size-one array
    offs = np.asarray(offs).item()
    sweep = np.asarray(sweep).item()
    npoints = int(np.asarray(npoints).item())

    # Build the axis
    axis_hz = -mlinspace(-sweep / 2, sweep / 2, npoints) + offs

    return axis_hz


def _grumble(
    offs: int | float | np.integer | np.floating, sweep: int | float | np.integer | np.floating, npoints: int
) -> None:
    """Input validation for sweep2ticks."""

    if not isnumeric(offs) or not np.isrealobj(offs) or np.size(offs) != 1:
        raise ValueError('offset must be a real scalar.')
    if not isnumeric(sweep) or not np.isrealobj(sweep) or np.size(sweep) != 1:
        raise ValueError('sweep must be a real scalar.')
    if (
        not isnumeric(npoints)
        or not np.isrealobj(npoints)
        or np.size(npoints) != 1
        or np.asarray(npoints).ravel()[0] < 1
        or not np.isfinite(np.asarray(npoints).ravel()[0])
        or np.asarray(npoints).ravel()[0] % 1 != 0
    ):
        raise ValueError('npoints must be a positive integer.')
