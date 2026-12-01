"""
Converts hyperfine couplings from milliTesla to Hz
(linear frequency). The milliTesla specification may be
defined as "the magnetic field at which the electron
frequency is equal to the frequency provided".

Syntax:

    hfc_hz = mt2hz(hfc_mt, g=None)

Arrays of any dimension are supported.

Parameters:

    hfc_mt     - an array of values in mT

    g          - electron g-factor; if this parameter
                 is skipped, free electron g-factor is
                 used for conversion

Outputs:

    hfc_hz     - an array of values in Hz

Translated from mt2hz.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=mt2hz.m

"""

from __future__ import annotations

import numpy as np

from spintropy import isnumeric


def mt2hz(hfc_mt: float | np.ndarray, g: float | None = None) -> float | np.ndarray:
    """Converts hyperfine couplings from milliTesla to Hz."""

    # Set the defaults
    if g is None:
        print('mt2hz: using free electron g-factor.')
        g = 2.0023193043622

    # Check consistency
    _grumble(hfc_mt, g)

    # Physical constants
    muB = 9.274009994e-24
    hbar = 1.054571628e-34

    # Compute the conversion factor
    C = 1e-3 * g * muB / (hbar * 2 * np.pi)

    # Do the conversion
    hfc_hz = C * hfc_mt

    return hfc_hz


def _grumble(hfc_mt: float | np.ndarray, g: int | float | np.integer | np.floating) -> None:
    """Input validation for mt2hz."""

    # Check that the hyperfine coupling is real and numeric
    if not isinstance(hfc_mt, (int, float, np.integer, np.floating, np.ndarray)) or not isnumeric(hfc_mt):
        raise ValueError('hfc_mt must be an array of real numbers.')
    if isinstance(hfc_mt, np.ndarray) and not np.isrealobj(hfc_mt):
        raise ValueError('hfc_mt must be an array of real numbers.')

    # Check that g is a real scalar
    if not isinstance(g, (int, float, np.integer, np.floating)) or isinstance(g, bool):
        raise ValueError('g must be a real number.')
    if isinstance(g, complex):
        raise ValueError('g must be a real number.')
