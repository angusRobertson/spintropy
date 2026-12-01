"""
Calculates a high-temperature estimate of the magnetic susceptibility
tensor from the user-supplied g-tensor. Syntax:

    chi = g2chi(g, T, S)

Parameters:

    g  - 3x3 g-tensor matrix in Bohr magneton units

    T  - absolute temperature in Kelvin

    S  - electron spin (1/2, 1, 3/2, etc.)

Outputs:

    chi - 3x3 magnetic susceptibility tensor in cubic Angstrom

Translated from g2chi.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    e.suturina@bath.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=g2chi.m

"""

from __future__ import annotations

import numpy as np

from spintropy import isnumeric


def g2chi(
    g: np.ndarray, T: int | float | np.integer | np.floating, S: int | float | np.integer | np.floating
) -> np.ndarray:
    """Computes magnetic susceptibility tensor from the g-tensor.

    Parameters
    ----------
    g : np.ndarray
        3x3 g-tensor matrix in Bohr magneton units.
    T : float
        Absolute temperature in Kelvin.
    S : float
        Electron spin quantum number (1/2, 1, 3/2, etc.).

    Returns
    -------
    chi : np.ndarray
        3x3 magnetic susceptibility tensor in cubic Angstrom.
    """

    # Check consistency
    _grumble(g, T, S)

    # Fundamental constants
    mu_b = 9.274009994e-24
    mu_0 = 4 * np.pi * 1e-7
    k_b = 1.38064852e-23

    # Reduce the temperature and the spin to Python numbers, so that a size-one array of any shape leaves chi 3x3
    T = np.asarray(T).item()
    S = np.asarray(S).item()

    # Curie law prefactor
    prefactor = S * (S + 1) * mu_0 * (mu_b**2) / (3 * k_b * T)

    # Get susceptibility tensor
    chi = 1e30 * prefactor * (g @ g.T)

    return chi


def _grumble(
    g: np.ndarray, T: int | float | np.integer | np.floating, S: int | float | np.integer | np.floating
) -> None:
    """Consistency enforcement for g2chi."""
    if (not np.isrealobj(g)) or (g.ndim != 2) or (g.shape != (3, 3)):
        raise ValueError('g must be a real 3x3 matrix.')
    if not (isnumeric(T) and np.isrealobj(T) and np.size(T) == 1 and np.asarray(T).ravel()[0] > 0):
        raise ValueError('T must be a positive real scalar.')
    if not (
        isnumeric(S)
        and np.isrealobj(S)
        and np.size(S) == 1
        and np.asarray(S).ravel()[0] > 0
        and (2 * np.asarray(S).ravel()[0]) % 1 == 0
    ):
        raise ValueError('S must be a positive integer or half-integer number.')
