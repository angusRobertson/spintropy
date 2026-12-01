"""
Exponential drop function. Produces an exponential fall-off from
a specified value to a specified value with the specified rate and
the number of points. Syntax:

    drop = expdrop(from_val, to_val, duration, npoints, drop_rate)

Parameters:

    from_val  - the value to drop from

    to_val    - the value to drop to

    duration  - drop duration, seconds

    npoints   - the number of discretisation points in the drop

    drop_rate - exponential drop rate, Hz

Outputs:

    drop      - a 1-D array of length npoints holding the
                fall-off

Translated from expdrop.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=expdrop.m

"""

from __future__ import annotations

import numpy as np

from spintropy import mlinspace


def expdrop(
    from_val: int | float | np.integer | np.floating,
    to_val: int | float | np.integer | np.floating,
    duration: int | float | np.integer | np.floating,
    npoints: int,
    drop_rate: int | float | np.integer | np.floating,
) -> np.ndarray:
    """Produces an exponential fall-off between two values.

    Parameters
    ----------
    from_val : float
        The value to drop from.
    to_val : float
        The value to drop to.
    duration : float
        Drop duration in seconds.
    npoints : int
        Number of discretisation points.
    drop_rate : float
        Exponential drop rate in Hz.

    Returns
    -------
    drop : ndarray
        Array of values along the exponential drop.
    """

    # Check consistency
    _grumble(from_val, to_val, duration, npoints, drop_rate)

    # Get the exponential drop parameters
    B = (from_val - to_val) / (1.0 - np.exp(-drop_rate * duration))
    A = from_val - B

    # Compute the drop
    drop = A + B * np.exp(-drop_rate * mlinspace(0, duration, int(npoints)))

    return drop


def _grumble(
    from_val: int | float | np.integer | np.floating,
    to_val: int | float | np.integer | np.floating,
    duration: int | float | np.integer | np.floating,
    npoints: int,
    drop_rate: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for expdrop inputs."""
    if (
        not isinstance(npoints, (int, float, np.integer, np.floating))
        or not np.isreal(npoints)
        or np.size(npoints) != 1
        or npoints < 1
        or npoints != int(npoints)
    ):
        raise ValueError('npoints variable must be a positive real integer')
    if (
        not isinstance(from_val, (int, float, np.integer, np.floating))
        or not np.isreal(from_val)
        or np.size(from_val) != 1
    ):
        raise ValueError('from variable must be a real number')
    if not isinstance(to_val, (int, float, np.integer, np.floating)) or not np.isreal(to_val) or np.size(to_val) != 1:
        raise ValueError('to variable must be a real number')
    if (
        not isinstance(duration, (int, float, np.integer, np.floating))
        or not np.isreal(duration)
        or np.size(duration) != 1
        or duration <= 0
    ):
        raise ValueError('duration variable must be a positive real number')
    if (
        not isinstance(drop_rate, (int, float, np.integer, np.floating))
        or not np.isreal(drop_rate)
        or np.size(drop_rate) != 1
        or drop_rate <= 0
    ):
        raise ValueError('drop_rate variable must be a positive real number')
