"""
Converts resonance offsets into chemical shifts.

Syntax:

    ppm = hz2ppm(hz, B0, nucleus)

Parameters:

    hz        - resonance offset in Hz

    B0        - magnet induction, Tesla

    nucleus   - a string specifying the isotope, e.g. '1H'

Outputs:

    ppm       - chemical shift in ppm

Note: signs of the magnetogyric ratios are preserved.

Translated from hz2ppm.m

MATLAB implementation author(s):

    mariagrazia.concilio@sjtu.edu.cn
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=hz2ppm.m

"""

from __future__ import annotations

import numpy as np

from spintropy import isnumeric

from spintropy import spin


def hz2ppm(hz: float | np.ndarray, B0: float | np.ndarray, nucleus: str) -> float | np.ndarray:
    """Converts resonance offsets into chemical shifts."""

    # Check consistency
    _grumble(hz, B0, nucleus)

    # Get the magnetogyric ratio
    _, gamma, _ = spin(nucleus)

    # Calculate chemical shift in ppm
    ppm = 1e6 * (2 * np.pi * hz) / (B0 * gamma)

    return ppm


def _grumble(hz: float | np.ndarray, B0: float | np.ndarray, nucleus: str) -> None:
    """Input validation for hz2ppm."""

    # Check that the resonance offset is real
    if not isinstance(hz, (int, float, np.integer, np.floating, np.ndarray)) or not isnumeric(hz):
        raise ValueError('resonance offset must be real.')
    if isinstance(hz, np.ndarray) and not np.isrealobj(hz):
        raise ValueError('resonance offset must be real.')

    # Check that the magnetic induction is real
    if not isinstance(B0, (int, float, np.integer, np.floating, np.ndarray)) or not isnumeric(B0):
        raise ValueError('magnetic induction must be a real number.')
    if isinstance(B0, np.ndarray) and (not np.isrealobj(B0) or B0.size != 1):
        raise ValueError('magnetic induction must be a real number.')

    # Check that the nucleus is a string
    if not isinstance(nucleus, str):
        raise ValueError('nucleus must be a character array.')
