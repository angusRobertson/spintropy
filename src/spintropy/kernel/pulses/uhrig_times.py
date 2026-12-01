"""
Uhrig's UDD decoupling sequence timings. Syntax:

                time_delays = uhrig_times(T, N)

Parameters:

    T - total duration of the sequence (sum of all delays)

    N - number of pulses in the sequence

Outputs:

    time_delays - list of delays between ideal pulses in
                  the UDD sequence; the first pulse goes
                  after the first delay, and there is a
                  delay after the last pulse

Translated from uhrig_times.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    a.j.allami@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=uhrig_times.m

"""

from __future__ import annotations

import numpy as np


def uhrig_times(T: int | float | np.integer | np.floating, N: int | np.integer) -> np.ndarray:
    """Returns Uhrig's UDD decoupling sequence timings."""

    # Check consistency
    _grumble(T, N)

    # Use the formula from WSW's 2009 JCP paper
    time_positions = T * (np.sin(np.pi * np.arange(1, N + 1) / (2 * N + 2)) ** 2 - 0.5)

    # Convert positions to delays
    time_delays = np.diff(time_positions)

    # Add the starting and the trailing delay
    chunk = (T - np.sum(time_delays)) / 2
    time_delays = np.concatenate([[chunk], time_delays, [chunk]])

    return time_delays


def _grumble(T: int | float | np.integer | np.floating, N: int | np.integer) -> None:
    """Input validation for uhrig_times."""
    if not np.isreal(T) or not np.isscalar(T) or not np.isfinite(T) or T <= 0:
        raise ValueError('T must be a finite positive real scalar.')
    if not np.isreal(N) or not np.isscalar(N) or not np.isfinite(N) or N < 1 or N != int(N):
        raise ValueError('N must be a finite positive real integer.')


# "In a legislative effort to force vendors to hand over the plaintext
# contents of encrypted communications, Prime Minister Malcom Turnbull
# was confronted with the pesky laws of mathematics; that is, that with
# properly implemented crypto, no one, including vendors, could simply
# decrypt the user data. Turnbull replied 'Well the laws of Australia
# prevail in Australia, I can assure you of that. The laws of mathema-
# tics are very commendable, but the only law that applies in Australia
# is the law of Australia'. Finally, some progress in the war on math!"
#
# Laudation for Malcolm Turnbull's Pwnie Award nomination
