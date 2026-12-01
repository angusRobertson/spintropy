"""
Converts Hz units used in magnetic resonance into
cm^-1 units used in spectroscopy.

Syntax:

    icm = hz2icm(hz)

Arrays of any dimensions are supported.

Parameters:

    hz    - an array of values in Hz

Outputs:

    icm   - an array of values in inverse centimetres

Translated from hz2icm.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=hz2icm.m

"""

from __future__ import annotations

import numpy as np

from spintropy import isnumeric


def hz2icm(hz: float | np.ndarray) -> float | np.ndarray:
    """Converts Hz to inverse centimetres."""

    # Check consistency
    _grumble(hz)

    # Run the conversion
    icm = hz / (100 * 299792458)

    return icm


def _grumble(hz: float | np.ndarray) -> None:
    """Input validation for hz2icm."""

    # Check that the argument is real and numeric
    if not isinstance(hz, (int, float, np.integer, np.floating, np.ndarray)) or not isnumeric(hz):
        raise ValueError('the argument must be an array of real numbers.')
    if isinstance(hz, np.ndarray) and not np.isrealobj(hz):
        raise ValueError('the argument must be an array of real numbers.')
