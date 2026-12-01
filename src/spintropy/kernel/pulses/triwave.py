"""
Returns a triangular waveform. Syntax:

    waveform = triwave(amplitude, frequency, time_grid)

Arguments:

    amplitude  -  amplitude at the tooth top

    frequency  -  waveform frequency, Hz

    time_grid  -  vector of time points, seconds

Outputs:

    waveform   -  waveform array of the same shape
                  as the time_grid input

Translated from triwave.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=triwave.m

"""

from __future__ import annotations

import numpy as np

from spintropy import sawtooth


def triwave(
    amplitude: int | float | np.integer | np.floating,
    frequency: int | float | np.integer | np.floating,
    time_grid: np.ndarray,
) -> np.ndarray:
    """Returns a triangular waveform."""

    # Check consistency
    _grumble(amplitude, frequency, time_grid)

    # Compute the waveform
    waveform = np.abs(sawtooth(amplitude, frequency, time_grid))

    return waveform


def _grumble(
    amplitude: int | float | np.integer | np.floating,
    frequency: int | float | np.integer | np.floating,
    time_grid: np.ndarray,
) -> None:
    """Input validation for triwave."""
    if not np.isscalar(amplitude) or not np.isreal(amplitude):
        raise ValueError('amplitude parameter must be a real number.')
    if not np.isscalar(frequency) or not np.isreal(frequency):
        raise ValueError('frequency parameter must be a real number.')
    if not np.isrealobj(np.asarray(time_grid)):
        raise ValueError('time_grid parameter must be a vector of real numbers.')


# I am here to determine whether what you had just done is simple
# incompetence or deliberate sabotage.
#
# Joseph Stalin, to his generals, in May 1941.
