"""
Converts full width at half-maximum (FWHM) of an NMR
signal into an approximation of the R2 rate. Syntax:

    r2rate = fwhm2rlx(fwhm)

Parameters:

    fwhm  - full width at half-maximum, Hz

Outputs:

    r2rate  - approximate R2 relaxation rate, Hz

Note: FWHM is not a reliable measure of the transverse
      relaxation rate. The value obtained from this
      function should be treated as an upper bound.

Note: Lorentzian line shape is assumed.

Translated from fwhm2rlx.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=fwhm2rlx.m

"""

from __future__ import annotations

import numpy as np

from spintropy import isnumeric


def fwhm2rlx(fwhm: float | np.ndarray) -> float | np.ndarray:
    """Converts FWHM of an NMR signal into an approximate R2 rate."""

    # Check consistency
    _grumble(fwhm)

    # Run the conversion
    r2rate = np.pi * fwhm

    return r2rate


def _grumble(fwhm: float | np.ndarray) -> None:
    """Input validation for fwhm2rlx."""
    if not isinstance(fwhm, (int, float, np.integer, np.floating, np.ndarray)) or not isnumeric(fwhm):
        raise ValueError('fwhm must be an array of positive real numbers.')
    if np.any(np.iscomplex(fwhm)):
        raise ValueError('fwhm must be an array of positive real numbers.')
    if np.any(np.asarray(fwhm) <= 0):
        raise ValueError('fwhm must be an array of positive real numbers.')
