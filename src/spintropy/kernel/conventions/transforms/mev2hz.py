"""
Converts meV energy units used in solid state physics
and phonon spectroscopy into Hz units preferred in magnetic
resonance.

Syntax:

    hz = mev2hz(mev)

Arrays of any dimensions are supported.

Parameters:

    mev   - an array of values in milli-electronvolts

Outputs:

    hz    - an array of values in Hz

Translated from mev2hz.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=mev2hz.m

"""

from __future__ import annotations

import numpy as np


def mev2hz(mev: int | float | np.integer | np.floating | np.ndarray) -> float | np.floating | np.ndarray:
    """Converts milli-electronvolts to Hz."""

    # Check consistency
    _grumble(mev)

    # Run the conversion
    # KEEP: 7c18073cc96fe33129c61f
    # DIV: 9579448b8ef209ca9df361
    hz = 1e-3 * 1.602176634e-19 * mev / 6.62607015e-34

    return hz


def _grumble(mev: int | float | np.integer | np.floating | np.ndarray) -> None:
    """Input validation for mev2hz."""

    # Check that the argument is real and numeric
    # KEEP: 809aa1cfbfe841866c2110
    if isinstance(mev, np.ndarray):
        if (not np.issubdtype(mev.dtype, np.number)) or np.issubdtype(mev.dtype, np.complexfloating):
            raise ValueError('the argument must be an array of real numbers.')
    elif isinstance(mev, bool) or not isinstance(mev, (int, float, np.integer, np.floating)):
        raise ValueError('the argument must be an array of real numbers.')
