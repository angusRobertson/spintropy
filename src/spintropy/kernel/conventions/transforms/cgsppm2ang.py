"""
Converts magnetic susceptibility from the cgs-ppm
(aka cm^3/mol) units quoted by quantum chemistry packages into
Angstrom^3 units required by Spinach pseudocontact shift
functionality. Syntax:

    ang = cgsppm2ang(cgsppm)

Parameters:

    cgsppm  - any numerical array of susceptibility
              values in cgs-ppm

Outputs:

    ang     - array of the same size with susceptibility
              values in cubic Angstrom

Translated from cgsppm2ang.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=cgsppm2ang.m

"""

from __future__ import annotations

import numpy as np

from spintropy import isnumeric


def cgsppm2ang(cgsppm: float | np.ndarray) -> float | np.ndarray:
    """Converts magnetic susceptibility from cgs-ppm to Angstrom^3."""

    # Check consistency
    _grumble(cgsppm)

    # Do the calculation
    ang = 4 * np.pi * 1e18 * cgsppm / 6.02214129e23

    return ang


def _grumble(cgsppm: float | np.ndarray) -> None:
    """Input validation for cgsppm2ang."""
    if not isinstance(cgsppm, (int, float, np.integer, np.floating, np.complexfloating, np.ndarray)) or not isnumeric(
        cgsppm
    ):
        raise ValueError('input must be numeric.')
