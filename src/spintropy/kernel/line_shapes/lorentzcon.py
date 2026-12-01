"""
Normalised Lorentzian function in magnetic resonance notation and
its convolution with a triangular function. Syntax:

    y = lorentzcon(offs, ampl, fwhm, x)

Parameters:

    offs - peak offset from zero - when this is a scalar,
           a Lorentzian is returned; when this is a vector
           with two elements, a convolution with a boxcar
           function is returned; when this is a vector
           with three elements, a convolution with a tri-
           angular function is returned.

    ampl - amplitude multiplier, scalar

    fwhm - full width at half-maximum, scalar

    x    - argument, array of any dimension

Outputs:

    y    - an array of values, same size as x

Translated from lorentzcon.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=lorentzcon.m

"""

from __future__ import annotations

import numpy as np


def lorentzcon(
    offs: float | np.ndarray,
    ampl: int | float | np.integer | np.floating,
    fwhm: int | float | np.integer | np.floating,
    x: np.ndarray,
) -> np.ndarray:
    """Normalised Lorentzian, or its convolution with a boxcar or a triangle.

    Parameters
    ----------
    offs : float or np.ndarray
        Peak offset(s). Scalar for a pure Lorentzian, two elements for a
        boxcar convolution, three elements for a triangular convolution.
    ampl : float
        Amplitude multiplier.
    fwhm : float
        Full width at half-maximum.
    x : np.ndarray
        Argument array.

    Returns
    -------
    np.ndarray
        Array of values, same shape as x.
    """

    # Check consistency
    _grumble(offs, ampl, fwhm, x)

    # Match the MEX numeric conversions
    # GAP: 5e7b2a91cd4630f8b7ae02
    offs = np.asarray(offs, dtype=float)
    ampl = np.asarray(ampl, dtype=float).ravel()[0]
    fwhm = np.asarray(fwhm, dtype=float).ravel()[0]
    x = np.asarray(x)
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(float)

    # Width parameter
    gam = fwhm / 2.0

    # Sort the offsets
    offs = np.sort(np.atleast_1d(offs).ravel(order='F'))

    # Similarity tolerance
    sim_tol = np.sqrt(np.finfo(float).eps) * np.linalg.norm(offs)

    # Single offset or all vertices identical
    if offs.size == 1 or offs[-1] - offs[0] <= sim_tol:
        # Just a Lorentzian curve
        c = np.mean(offs)
        y = (ampl / (np.pi * gam)) / (1 + ((x - c) / gam) ** 2)

    # Two distinct vertices
    elif offs.size == 2:
        # Lorentzian convolution with a boxcar function
        y = (ampl / (np.pi * (offs[1] - offs[0]))) * (np.arctan2(offs[1] - x, gam) - np.arctan2(offs[0] - x, gam))

    # Vertices 0 and 1 identical
    elif offs[1] - offs[0] <= sim_tol:
        # Update the offsets
        o = np.array([np.mean(offs[0:2]), offs[2]])

        # Lorentzian convolution with a right-angle triangle
        d = o[0] - o[1]
        y = (
            (2 * ampl / np.pi) * ((x - o[1]) / (d * d)) * np.arctan2(o[0] - x, gam)
            + (2 * ampl / np.pi) * ((o[1] - x) / (d * d)) * np.arctan2(o[1] - x, gam)
            + ((ampl * gam / np.pi) / (d * d)) * np.log(((o[0] - x) ** 2 + gam**2) / ((o[1] - x) ** 2 + gam**2))
        )

    # Vertices 1 and 2 identical
    elif offs[2] - offs[1] <= sim_tol:
        # Update the offsets
        o = np.array([offs[0], np.mean(offs[1:3])])

        # Lorentzian convolution with a right-angle triangle
        d = o[0] - o[1]
        y = (
            (2 * ampl / np.pi) * ((o[0] - x) / (d * d)) * np.arctan2(o[0] - x, gam)
            + (2 * ampl / np.pi) * ((x - o[0]) / (d * d)) * np.arctan2(o[1] - x, gam)
            + ((ampl * gam / np.pi) / (d * d)) * np.log(((o[1] - x) ** 2 + gam**2) / ((o[0] - x) ** 2 + gam**2))
        )

    else:
        # Lorentzian convolution with a general triangle
        d01 = offs[0] - offs[1]
        d02 = offs[0] - offs[2]
        d12 = offs[1] - offs[2]

        y = (
            (2 * ampl / np.pi) * ((offs[0] - x) / (d01 * d02)) * np.arctan2(offs[0] - x, gam)
            + (2 * ampl / np.pi) * ((x - offs[1]) / (d01 * d12)) * np.arctan2(offs[1] - x, gam)
            + (2 * ampl / np.pi) * ((x - offs[2]) / (d02 * (-d12))) * np.arctan2(offs[2] - x, gam)
            + ((ampl * gam / np.pi) / (d01 * d02))
            * np.log(((offs[1] - x) ** 2 + gam**2) / ((offs[0] - x) ** 2 + gam**2))
            + ((ampl * gam / np.pi) / (d02 * (-d12)))
            * np.log(((offs[2] - x) ** 2 + gam**2) / ((offs[1] - x) ** 2 + gam**2))
        )

    return y


def _grumble(
    offs: float | np.ndarray,
    ampl: int | float | np.integer | np.floating,
    fwhm: int | float | np.integer | np.floating,
    x: np.ndarray,
) -> None:
    """Consistency enforcement for lorentzcon inputs."""
    offs_arr = np.asarray(offs)
    if not _is_real_numeric(offs_arr) or offs_arr.size not in (1, 2, 3) or not np.all(np.isfinite(offs_arr)):
        raise ValueError('offs must be a finite real vector with one, two, or three elements.')
    ampl_val = np.asarray(ampl)
    if not _is_real_numeric(ampl_val) or ampl_val.size != 1 or not np.all(np.isfinite(ampl_val)):
        raise ValueError('ampl must be a finite real scalar.')
    x_arr = np.asarray(x)
    if not _is_real_numeric(x_arr) or not np.all(np.isfinite(x_arr)):
        raise ValueError('x must be an array of finite real numbers.')
    fwhm_val = np.asarray(fwhm)
    if (
        not _is_real_numeric(fwhm_val)
        or fwhm_val.size != 1
        or not np.all(np.isfinite(fwhm_val))
        or fwhm_val.ravel()[0] <= 0
    ):
        raise ValueError('fwhm must be a finite positive real number.')


def _is_real_numeric(array: np.ndarray) -> bool:
    """True for a numeric array whose dtype is not complex.

    A complex dtype is refused even when every imaginary part is zero, and a
    boolean array is not numeric.
    """

    return bool(np.issubdtype(array.dtype, np.number)) and not np.issubdtype(array.dtype, np.complexfloating)
