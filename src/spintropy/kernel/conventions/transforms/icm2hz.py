"""
Converts cm^-1 units used in spectroscopy into Hz
units preferred in magnetic resonance.

Syntax:

    hz = icm2hz(icm)

Arrays of any dimensions are supported.

Parameters:

    icm   - an array of values in inverse centimetres

Outputs:

    hz    - an array of values in Hz

Translated from icm2hz.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=icm2hz.m

"""

from __future__ import annotations

import numpy as np

from spintropy import isnumeric


def icm2hz(icm: float | np.ndarray) -> float | np.ndarray:
    """Converts inverse centimetres to Hz."""

    # Check consistency
    _grumble(icm)

    # Run the conversion
    hz = 100 * 299792458 * icm

    return hz


def _grumble(icm: float | np.ndarray) -> None:
    """Input validation for icm2hz."""

    # Check that the argument is real and numeric
    if not isinstance(icm, (int, float, np.integer, np.floating, np.ndarray)) or not isnumeric(icm):
        raise ValueError('the argument must be an array of real numbers.')
    if isinstance(icm, np.ndarray) and not np.isrealobj(icm):
        raise ValueError('the argument must be an array of real numbers.')
