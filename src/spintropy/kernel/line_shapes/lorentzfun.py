"""
Normalised Lorentzian function in magnetic resonance notation
with a phase distortion. Syntax:

    real_part, imag_part = lorentzfun(offs, ampl, fwhm, x, phi)

Parameters:

    offs - peak offset from zero

    ampl - amplitude multiplier, scalar

    fwhm - full width at half-maximum, scalar

    x    - argument, array of any dimension

    phi  - phase distortion, radians

Outputs:

    real_part - an array of values, same size as x

    imag_part - an array of values, same size as x

Translated from lorentzfun.m

MATLAB implementation author(s):

    u.rasulov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=lorentzfun.m

"""

from __future__ import annotations

import numpy as np

from spintropy import isnumeric


def lorentzfun(
    offs: int | float | np.integer | np.floating,
    ampl: int | float | np.integer | np.floating,
    fwhm: int | float | np.integer | np.floating,
    x: np.ndarray,
    phi: int | float | np.integer | np.floating,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalised Lorentzian with phase distortion.

    Parameters
    ----------
    offs : float
        Peak offset from zero.
    ampl : float
        Amplitude multiplier.
    fwhm : float
        Full width at half-maximum.
    x : np.ndarray
        Argument array.
    phi : float
        Phase distortion in radians.

    Returns
    -------
    real_part : np.ndarray
        Real (absorption) part with phase mixing.
    imag_part : np.ndarray
        Imaginary (dispersion) part with phase mixing.
    """

    # Check consistency
    _grumble(offs, ampl, fwhm, x, phi)

    x = np.asarray(x, dtype=float)

    # Reduce the four parameters to scalars, since each may arrive as a size-one array
    offs = np.asarray(offs).ravel()[0]
    ampl = np.asarray(ampl).ravel()[0]
    fwhm = np.asarray(fwhm).ravel()[0]
    phi = np.asarray(phi).ravel()[0]

    # Width parameter
    gam = fwhm / 2.0

    # Absorption and dispersion components
    lorentz = (ampl / (2 * np.pi * gam)) / (1 + ((x - offs) / gam) ** 2)
    dispersion = ((x - offs) / gam) * lorentz

    # Calculate output with phase mixing
    real_part = lorentz * np.cos(phi) - dispersion * np.sin(phi)
    imag_part = lorentz * np.sin(phi) + dispersion * np.cos(phi)

    return real_part, imag_part


def _grumble(
    offs: int | float | np.integer | np.floating,
    ampl: int | float | np.integer | np.floating,
    fwhm: int | float | np.integer | np.floating,
    x: np.ndarray,
    phi: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for lorentzfun inputs."""
    x_arr = np.asarray(x)
    if not np.issubdtype(x_arr.dtype, np.number) or np.issubdtype(x_arr.dtype, np.complexfloating):
        raise ValueError('x must be an array of real numbers.')
    if not isnumeric(fwhm) or not np.isrealobj(fwhm) or np.size(fwhm) != 1 or np.asarray(fwhm).ravel()[0] <= 0:
        raise ValueError('fwhm must be a positive real scalar.')
    if not isnumeric(offs) or not np.isrealobj(offs) or np.size(offs) != 1:
        raise ValueError('offs must be a real scalar.')
    if not isnumeric(ampl) or not np.isrealobj(ampl) or np.size(ampl) != 1:
        raise ValueError('ampl must be a real scalar.')
    if not isnumeric(phi) or not np.isrealobj(phi) or np.size(phi) != 1:
        raise ValueError('phi must be a real scalar.')
