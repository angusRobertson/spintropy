"""
Converts hyperfine couplings from MHz (linear
frequency) to Gauss. The Gauss specification may be defined
as "the magnetic field at which the electron frequency is
equal to the frequency provided".

Syntax:

    hfc_gauss = mhz2gauss(hfc_mhz, g=None)

Arrays of any dimensions are supported.

Parameters:

    hfc_mhz    - an array of values in MHz

    g          - electron g-factor; if this parameter
                 is skipped, free electron g-factor is
                 used for conversion

Outputs:

    hfc_gauss  - an array of values in Gauss

Translated from mhz2gauss.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=mhz2gauss.m

"""

from __future__ import annotations

import numpy as np

from spintropy import isnumeric


def mhz2gauss(hfc_mhz: float | np.ndarray, g: float | None = None) -> float | np.ndarray:
    """Converts hyperfine couplings from MHz to Gauss."""

    # Set the defaults
    if g is None:
        print('mhz2gauss: using free electron g-factor.')
        g = 2.0023193043622

    # Check consistency
    _grumble(hfc_mhz, g)

    # Physical constants
    muB = 9.274009994e-24
    hbar = 1.054571628e-34

    # Compute the conversion factor
    C = 1e-10 * g * muB / (hbar * 2 * np.pi)

    # Do the conversion
    hfc_gauss = hfc_mhz / C

    return hfc_gauss


def _grumble(hfc_mhz: float | np.ndarray, g: int | float | np.integer | np.floating) -> None:
    """Input validation for mhz2gauss."""

    # Check that the hyperfine coupling is real and numeric
    if not isinstance(hfc_mhz, (int, float, np.integer, np.floating, np.ndarray)) or not isnumeric(hfc_mhz):
        raise ValueError('hfc_gauss must be an array of real numbers.')
    if isinstance(hfc_mhz, np.ndarray) and not np.isrealobj(hfc_mhz):
        raise ValueError('hfc_gauss must be an array of real numbers.')

    # Check that g is a real scalar
    if not isinstance(g, (int, float, np.integer, np.floating)) or isinstance(g, bool):
        raise ValueError('g must be a real number.')
    if isinstance(g, complex):
        raise ValueError('g must be a real number.')
