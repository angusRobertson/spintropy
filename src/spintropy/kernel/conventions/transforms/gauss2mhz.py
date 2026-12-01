"""
Converts hyperfine couplings from Gauss to MHz
(linear frequency). The Gauss specification may be defined
as "the magnetic field at which the electron frequency is
equal to the frequency provided".

Syntax:

    hfc_mhz = gauss2mhz(hfc_gauss, g=None)

Arrays of any dimensions are supported.

Parameters:

    hfc_gauss  - an array of values in Gauss

    g          - electron g-factor; if this parameter
                 is skipped, free electron g-factor is
                 used for conversion

Outputs:

    hfc_mhz   - an array of values in MHz

Translated from gauss2mhz.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=gauss2mhz.m

"""

from __future__ import annotations

import numpy as np

from spintropy import isnumeric


def gauss2mhz(hfc_gauss: float | np.ndarray, g: float | None = None) -> float | np.ndarray:
    """Converts hyperfine couplings from Gauss to MHz."""

    # Set the defaults
    if g is None:
        print('gauss2mhz: using free electron g-factor.')
        g = 2.0023193043622

    # Check consistency
    _grumble(hfc_gauss, g)

    # Physical constants
    muB = 9.274009994e-24
    hbar = 1.054571628e-34

    # Compute the conversion factor
    C = 1e-10 * g * muB / (hbar * 2 * np.pi)

    # Do the conversion
    hfc_mhz = C * hfc_gauss

    return hfc_mhz


def _grumble(hfc_gauss: float | np.ndarray, g: int | float | np.integer | np.floating) -> None:
    """Input validation for gauss2mhz."""

    # Check that the hyperfine coupling is real and numeric
    if not isinstance(hfc_gauss, (int, float, np.integer, np.floating, np.ndarray)) or not isnumeric(hfc_gauss):
        raise ValueError('hfc_gauss must be an array of real numbers.')
    if isinstance(hfc_gauss, np.ndarray) and not np.isrealobj(hfc_gauss):
        raise ValueError('hfc_gauss must be an array of real numbers.')

    # Check that g is a real scalar
    if not isinstance(g, (int, float, np.integer, np.floating)) or not isnumeric(g):
        raise ValueError('g must be a real number.')
    if isinstance(g, complex):
        raise ValueError('g must be a real number.')
