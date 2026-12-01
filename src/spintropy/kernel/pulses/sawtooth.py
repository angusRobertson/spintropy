"""
Returns a saw-tooth waveform. Syntax:

    waveform = sawtooth(amplitude, frequency, time_grid)

Arguments:

    amplitude  -  amplitude at the tooth top

    frequency  -  waveform frequency in teeth per second

    time_grid  -  grid of time points, seconds

Outputs:

    waveform   -  waveform array of the same shape
                  as the time_grid input

Translated from sawtooth.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=sawtooth.m

"""

from __future__ import annotations

import numpy as np


def sawtooth(
    amplitude: int | float | np.integer | np.floating,
    frequency: int | float | np.integer | np.floating,
    time_grid: np.ndarray,
) -> np.ndarray:
    """Returns a saw-tooth waveform."""

    # Check consistency
    _grumble(amplitude, frequency, time_grid)

    # Compute the waveform
    # DIV: 798c32608db1ec87e57f8e
    waveform = amplitude * (2 * frequency * _mod(time_grid, 1 / frequency) - 1)

    return waveform


def _mod(x: np.ndarray, y: int | float | np.integer | np.floating) -> np.ndarray:
    """MATLAB's mod for a finite real array and a positive finite divisor."""

    # Single precision arithmetic only when both operands are single
    x = np.asarray(x)
    y_class = np.asarray(y).dtype
    work = np.float32 if (x.dtype == np.float32 and y_class == np.float32) else np.float64
    xw = x.astype(work)
    yw = np.asarray(y).astype(work)

    # Floored remainder
    r = np.mod(xw, yw)

    # Zero the remainder where x/y is within round-off of an integer
    if yw > np.floor(yw):
        q = np.abs(xw / yw)
        r = np.where(np.abs(q - np.floor(q + 0.5)) > np.finfo(work).eps * q, r, 0.0)

    # Single precision result when either operand is single
    if x.dtype == np.float32 or y_class == np.float32:
        r = r.astype(np.float32)

    return r


def _grumble(
    amplitude: int | float | np.integer | np.floating,
    frequency: int | float | np.integer | np.floating,
    time_grid: np.ndarray,
) -> None:
    """Input validation for sawtooth."""
    if (
        np.size(amplitude) != 1
        or not np.issubdtype(np.asarray(amplitude).dtype, np.number)
        or not np.isrealobj(amplitude)
        or not np.all(np.isfinite(amplitude))
    ):
        raise ValueError('amplitude parameter must be a finite real scalar.')
    if (
        np.size(frequency) != 1
        or not np.issubdtype(np.asarray(frequency).dtype, np.number)
        or not np.isrealobj(frequency)
        or not np.all(np.isfinite(frequency))
        or np.asarray(frequency) <= 0
    ):
        raise ValueError('frequency parameter must be a positive finite real scalar.')
    if (
        not np.issubdtype(np.asarray(time_grid).dtype, np.number)
        or not np.isrealobj(time_grid)
        or np.any(~np.isfinite(time_grid))
    ):
        raise ValueError('time_grid parameter must be a finite real array.')


# They're all aristocrats, that's true... because they know that there's
# no such thing as a lousy job - only lousy men who don't care to do it.
#
# Ayn Rand
