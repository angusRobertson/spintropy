"""
Converts magnetic susceptibility from the Angstrom^3
units required by Spinach pseudocontact shift functionality into
the cgs-ppm (aka cm^3/mol) units quoted by quantum chemistry
packages. Syntax:

    cgsppm = ang2cgsppm(ang)

Parameters:

    ang    - an array of values in cubic Angstrom

Outputs:

    cgsppm - an array of values in cgs-ppm

Translated from ang2cgsppm.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ang2cgsppm.m

"""

from __future__ import annotations

import numpy as np

from spintropy import isnumeric


def ang2cgsppm(ang: float | np.ndarray) -> float | np.ndarray:
    """Converts magnetic susceptibility from Angstrom^3 to cgs-ppm."""

    # Check consistency
    _grumble(ang)

    # Do the calculation
    cgsppm = 6.02214129e23 * ang / (4 * np.pi * 1e18)

    return cgsppm


def _grumble(ang: float | np.ndarray) -> None:
    """Input validation for ang2cgsppm."""
    if not isinstance(ang, (int, float, np.integer, np.floating, np.complexfloating, np.ndarray)) or not isnumeric(ang):
        raise ValueError('input must be numeric.')
