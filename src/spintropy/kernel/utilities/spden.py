"""
Lorentzian spectral density function for rotational
diffusion at the user-specified frequency. Syntax:

    J = spden(L, D, omega)

Parameters:

    L     - spherical rank, use 2 for common NMR
            mechanisms such as dipolar relaxation

    D     - rotational diffusion coefficient, s^{-1}

    omega - frequency, rad/s

Outputs:

    J     - spectral density function value

Translated from spden.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=spden.m

"""

from __future__ import annotations

import numpy as np


def spden(L: int, D: int | float | np.integer | np.floating, omega: int | float | np.integer | np.floating) -> float:
    """Computes the Lorentzian spectral density for rotational diffusion.

    Parameters
    ----------
    L : int
        Spherical rank (positive integer, typically 2 for NMR).
    D : float
        Rotational diffusion coefficient in s^-1 (positive).
    omega : float
        Frequency in rad/s.

    Returns
    -------
    float
        Spectral density function value.
    """

    # Check consistency
    _grumble(L, D, omega)

    # Get the correlation time
    tau_c = 1.0 / (L * (L + 1) * D)

    # Get the spectral density
    J = (tau_c / (2 * L + 1)) / (1.0 + (tau_c * omega) ** 2)

    return J


def _grumble(L: int, D: int | float | np.integer | np.floating, omega: int | float | np.integer | np.floating) -> None:
    """Input validation for spden."""

    if not isinstance(L, (int,)) or L < 1:
        raise ValueError('L must be a positive integer.')
    if not isinstance(D, (int, float)) or D <= 0:
        raise ValueError('D must be a positive real scalar.')
    if not isinstance(omega, (int, float)):
        raise ValueError('omega must be a real scalar.')
