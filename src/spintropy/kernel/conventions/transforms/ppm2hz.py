"""
Converts chemical shifts into resonance offsets.

Syntax:

    hz = ppm2hz(ppm, B0, nucleus)

Parameters:

    ppm       - chemical shift in ppm

    B0        - magnet induction, Tesla

    nucleus   - a string specifying the isotope, e.g. '1H'

Outputs:

    hz        - resonance offset in Hz

Note: signs of the magnetogyric ratios are preserved.

Translated from ppm2hz.m

MATLAB implementation author(s):

    mariagrazia.concilio@sjtu.edu.cn
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ppm2hz.m

"""

from __future__ import annotations

import numpy as np

from spintropy import isnumeric

from spintropy import spin


def ppm2hz(ppm: float | np.ndarray, B0: float | np.ndarray, nucleus: str) -> float | np.ndarray:
    """Converts chemical shifts into resonance offsets."""

    # Check consistency
    _grumble(ppm, B0, nucleus)

    # Get the magnetogyric ratio
    _, gamma, _ = spin(nucleus)

    # Calculate resonance offset in Hz
    hz = 1e-6 * ppm * (B0 * gamma / (2 * np.pi))

    return hz


def _grumble(ppm: float | np.ndarray, B0: float | np.ndarray, nucleus: str) -> None:
    """Input validation for ppm2hz."""

    # Check that the chemical shift is real
    if not isinstance(ppm, (int, float, np.integer, np.floating, np.ndarray)) or not isnumeric(ppm):
        raise ValueError('chemical shift must be real.')
    if isinstance(ppm, np.ndarray) and not np.isrealobj(ppm):
        raise ValueError('chemical shift must be real.')

    # Check that the magnetic induction is real
    if not isinstance(B0, (int, float, np.integer, np.floating, np.ndarray)) or not isnumeric(B0):
        raise ValueError('magnetic induction must be a real number.')
    if isinstance(B0, np.ndarray) and (not np.isrealobj(B0) or B0.size != 1):
        raise ValueError('magnetic induction must be a real number.')

    # Check that the nucleus is a string
    if not isinstance(nucleus, str):
        raise ValueError('nucleus must be a character array.')
