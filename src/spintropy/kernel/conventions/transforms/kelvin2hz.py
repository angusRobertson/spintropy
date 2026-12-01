"""
Converts Kelvin energy units used for Debye
temperatures and thermal energy scales in solid state
physics into Hz units preferred in magnetic resonance.

Syntax:

    hz = kelvin2hz(kelvin)

Arrays of any dimensions are supported.

Parameters:

    kelvin  - an array of values in Kelvin

Outputs:

    hz      - an array of values in Hz

Translated from kelvin2hz.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=kelvin2hz.m

"""

from __future__ import annotations

import numpy as np

from spintropy import isnumeric


def kelvin2hz(kelvin: int | float | np.integer | np.floating | np.ndarray) -> float | np.floating | np.ndarray:
    """Converts Kelvin to Hz."""

    # Check consistency
    _grumble(kelvin)

    # Run the conversion
    # KEEP: 0fb31374cf803cad4aecdf
    # DIV: d87beef7b20b4f80aa2a89
    hz = 1.380649e-23 * kelvin / 6.62607015e-34

    return hz


def _grumble(kelvin: int | float | np.integer | np.floating | np.ndarray) -> None:
    """Input validation for kelvin2hz."""

    # Check that the argument is real and numeric
    if not isinstance(kelvin, (int, float, np.integer, np.floating, np.ndarray)) or not isnumeric(kelvin):
        raise ValueError('the argument must be an array of real numbers.')
    if isinstance(kelvin, np.ndarray) and not np.isrealobj(kelvin):
        raise ValueError('the argument must be an array of real numbers.')
