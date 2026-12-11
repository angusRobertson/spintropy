"""
Converts g-tensor units into electron Zeeman frequency
units. Syntax:

    f = g2freq(g, B)

Parameters:

    g  -  frequency in g-tensor units (Bohr magnetons)

    B  -  magnet field in Tesla

Outputs:

    f  -  frequency in Hz

Translated from g2freq.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=g2freq.m

"""

from __future__ import annotations

import numpy as np

from spintropy import isnumeric
from spintropy import spin


def g2freq(g: float | np.ndarray, B: float | np.ndarray) -> float | np.ndarray:
    """Converts g-tensor units into electron Zeeman frequency units."""

    # Check consistency
    _grumble(g, B)

    # Get the free electron carrier frequency
    _, gamma_e, _ = spin('E')
    omega = B * gamma_e / (2 * np.pi)

    # Scale the frequency
    f = g * omega / 2.0023193043622

    return f


def _grumble(g: float | np.ndarray, B: float | np.ndarray) -> None:
    """Input validation for g2freq."""
    if (
        (not isinstance(g, (int, float, np.integer, np.floating, np.ndarray)) or not isnumeric(g))
        or np.any(np.iscomplex(g))
        or not np.all(np.isfinite(g))
    ):
        raise ValueError('g must be a finite real numeric array.')
    if (
        (not isinstance(B, (int, float, np.integer, np.floating, np.ndarray)) or not isnumeric(B))
        or np.size(B) != 1
        or np.any(np.iscomplex(B))
        or not np.all(np.isfinite(B))
    ):
        raise ValueError('B must be a finite real scalar.')
