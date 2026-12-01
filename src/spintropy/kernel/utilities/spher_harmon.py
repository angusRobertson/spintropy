"""
Spherical harmonics. Syntax:

    Y = spher_harmon(l, m, theta, phi)

Parameters:

    l        - L quantum number

    m        - M quantum number

    theta    - an array of theta angles in radians

    phi      - an array of phi angles in radians

Outputs:

    Y        - an array of spherical harmonics
               evaluated at the angles specified

Translated from spher_harmon.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=spher_harmon.m

"""

from __future__ import annotations

import numpy as np
from scipy.special import lpmv


def spher_harmon(l: int, m: int, theta: np.ndarray | list[float], phi: np.ndarray | list[float]) -> np.ndarray:
    """Evaluates spherical harmonics at the specified angles.

    Uses Schmidt semi-normalised associated Legendre functions.

    Parameters
    ----------
    l : int
        Orbital quantum number (non-negative integer).
    m : int
        Magnetic quantum number, must satisfy -l <= m <= l.
    theta : array_like
        Polar angles in radians.
    phi : array_like
        Azimuthal angles in radians.

    Returns
    -------
    ndarray
        Complex spherical harmonic values, same shape as theta/phi.
    """

    # Check consistency
    _grumble(l, m, theta, phi)

    # Convert to arrays
    theta = np.asarray(theta, dtype=float)
    phi = np.asarray(phi, dtype=float)

    # Compute Schmidt semi-normalised associated Legendre functions
    abs_m = abs(m)
    cos_theta = np.cos(theta)

    # Get P_l^|m|(cos(theta)) from scipy
    P = lpmv(abs_m, l, cos_theta)

    # Convert to Schmidt semi-normalisation, S_l^m = (-1)^m sqrt(2 (l-m)!/(l+m)!) P_l^m
    # for m > 0, the P_l^m from lpmv including the Condon-Shortley phase
    if abs_m == 0:
        S = P
    else:
        # Schmidt factor: (-1)^|m| * sqrt(2 * (l-|m|)! / (l+|m|)!)
        from math import lgamma

        log_factor = 0.5 * (np.log(2) + lgamma(l - abs_m + 1) - lgamma(l + abs_m + 1))
        S = ((-1) ** abs_m) * np.exp(log_factor) * P

    # Make spherical harmonics
    if m == 0:
        Y = np.sqrt((2 * l + 1) / (4 * np.pi)) * S * np.exp(1j * m * phi)
    else:
        Y = np.sqrt((2 * l + 1) / (4 * np.pi)) * S * np.exp(1j * m * phi) / np.sqrt(2)

    # Flip the sign if needed (Condon-Shortley phase for odd positive m)
    if m > 0 and m % 2 == 1:
        Y = -Y

    return Y


def _grumble(l: int, m: int, theta: np.ndarray | list[float], phi: np.ndarray | list[float]) -> None:
    """Input validation for spher_harmon."""

    if not isinstance(l, (int, np.integer)) or l < 0:
        raise ValueError('l must be a non-negative integer.')
    if not isinstance(m, (int, np.integer)) or m < -l or m > l:
        raise ValueError('m must be an integer from [-l, l] interval.')

    theta = np.asarray(theta)
    if not np.isrealobj(theta):
        raise ValueError('theta must be numeric and real.')

    phi = np.asarray(phi)
    if not np.isrealobj(phi):
        raise ValueError('phi must be numeric and real.')
