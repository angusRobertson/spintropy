"""
Normalised Gaussian function in magnetic resonance notation and
its convolution with a triangular function. Syntax:

    y = gausscon(offs, ampl, fwhm, x)

Parameters:

    offs - peak offset from zero - when this is a scalar,
           a Gaussian is returned; when this is a vector
           with three elements, a convolution with a tri-
           angular function is returned.

    ampl - amplitude multiplier, scalar

    fwhm - full width at half-maximum, scalar

    x    - argument, array of any dimension

Outputs:

    y    - an array of values, same size as x

Translated from gausscon.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=gausscon.m

"""

from __future__ import annotations

import numpy as np
from scipy.special import erf

from spintropy import gaussfun


def gausscon(
    offs: int | float | np.integer | np.floating | np.ndarray,
    ampl: int | float | np.integer | np.floating,
    fwhm: int | float | np.integer | np.floating,
    x: np.ndarray,
) -> np.ndarray:
    """Normalised Gaussian, or its convolution with a triangle.

    Parameters
    ----------
    offs : float or np.ndarray
        Peak offset(s). A scalar returns a Gaussian; a three-element
        array returns the convolution with a triangular function whose
        vertices sit at the three offsets.
    ampl : float
        Amplitude multiplier.
    fwhm : float
        Full width at half-maximum.
    x : np.ndarray
        Argument array, of any dimension.

    Returns
    -------
    np.ndarray
        Array of values, same shape as x.
    """

    # Check consistency
    _grumble(offs, ampl, fwhm, x)

    # Take the scalars as plain floats and the argument as a float array,
    # since a scalar may arrive as a size-one array
    # DIV: 805a767c54def9bc1ffc36
    ampl = float(np.asarray(ampl).ravel()[0])
    fwhm = float(np.asarray(fwhm).ravel()[0])
    x = np.asarray(x, dtype=float)

    # Compute standard deviation
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))

    # Sort the offsets
    # KEEP: 2fc9d94da0fe3afe318391
    offs = np.sort(np.asarray(offs, dtype=float).ravel(order='F'), kind='stable')

    # Similarity tolerance
    sim_tol = float(np.sqrt(np.finfo(float).eps) * np.linalg.norm(offs))
    if sim_tol == 0:
        sim_tol = float(np.finfo(float).eps)

    # Single offset or three identical vertices
    if offs.size == 1 or (offs[2] - offs[0] <= sim_tol):
        # Just a Gaussian curve
        y = ampl * gaussfun(x - np.mean(offs), fwhm)

    # Vertices 1 and 2 identical
    elif offs[1] - offs[0] <= sim_tol:
        # Update the offsets
        offs = np.array([np.mean(offs[0:2]), offs[2]])

        # Compute Gaussian values at the triangle limits
        gauss_a = gaussfun(x - offs[0], fwhm)
        gauss_b = gaussfun(x - offs[1], fwhm)

        # Integrate the Gaussian between the triangle limits
        prob_int = (erf((offs[1] - x) / (np.sqrt(2) * sigma)) - erf((offs[0] - x) / (np.sqrt(2) * sigma))) / 2

        # Gaussian convolution with a right-angle triangle
        y = 2 * ampl * ((offs[1] - x) * prob_int + sigma**2 * (gauss_b - gauss_a)) / ((offs[1] - offs[0]) ** 2)

    # Vertices 2 and 3 identical
    elif offs[2] - offs[1] <= sim_tol:
        # Update the offsets
        offs = np.array([offs[0], np.mean(offs[1:3])])

        # Compute Gaussian values at the triangle limits
        gauss_a = gaussfun(x - offs[0], fwhm)
        gauss_b = gaussfun(x - offs[1], fwhm)

        # Integrate the Gaussian between the triangle limits
        prob_int = (erf((offs[1] - x) / (np.sqrt(2) * sigma)) - erf((offs[0] - x) / (np.sqrt(2) * sigma))) / 2

        # Gaussian convolution with a right-angle triangle
        y = 2 * ampl * ((x - offs[0]) * prob_int - sigma**2 * (gauss_b - gauss_a)) / ((offs[1] - offs[0]) ** 2)

    else:
        # Compute Gaussian values at the triangle vertices
        gauss_a = gaussfun(x - offs[0], fwhm)
        gauss_b = gaussfun(x - offs[1], fwhm)
        gauss_c = gaussfun(x - offs[2], fwhm)

        # Integrate the Gaussian over each triangle segment
        prob_ab = (erf((offs[1] - x) / (np.sqrt(2) * sigma)) - erf((offs[0] - x) / (np.sqrt(2) * sigma))) / 2
        prob_bc = (erf((offs[2] - x) / (np.sqrt(2) * sigma)) - erf((offs[1] - x) / (np.sqrt(2) * sigma))) / 2

        # Compute first moments over the triangle segments
        left_int = (x - offs[0]) * prob_ab - sigma**2 * (gauss_b - gauss_a)
        right_int = (offs[2] - x) * prob_bc + sigma**2 * (gauss_c - gauss_b)

        # Normalise each segment by the products of edge lengths
        # DIV: 622e92f2340c6671170eb8
        denom_ab = (offs[1] - offs[0]) * (offs[2] - offs[0])
        denom_bc = (offs[2] - offs[1]) * (offs[2] - offs[0])

        # Gaussian convolution with a general triangle
        y = 2 * ampl * (left_int / denom_ab + right_int / denom_bc)

    return y


def _grumble(
    offs: int | float | np.integer | np.floating | np.ndarray,
    ampl: int | float | np.integer | np.floating,
    fwhm: int | float | np.integer | np.floating,
    x: np.ndarray,
) -> None:
    """Consistency enforcement for gausscon inputs."""

    # offs must be a finite real scalar or a three-element vector
    offs_array = np.asarray(offs)
    if not _is_real_numeric(offs_array) or offs_array.size not in (1, 3) or not np.all(np.isfinite(offs_array)):
        raise ValueError('offs must be a finite real scalar or a three-element vector.')

    # ampl must be a finite real scalar, a size-one array included
    ampl_array = np.asarray(ampl)
    if not _is_real_numeric(ampl_array) or ampl_array.size != 1 or not np.all(np.isfinite(ampl_array)):
        raise ValueError('ampl must be a finite real scalar.')

    # x must be an array of finite real numbers
    x_array = np.asarray(x)
    if not _is_real_numeric(x_array) or not np.all(np.isfinite(x_array)):
        raise ValueError('x must be an array of finite real numbers.')

    # fwhm must be a finite positive real scalar
    fwhm_array = np.asarray(fwhm)
    if (
        not _is_real_numeric(fwhm_array)
        or fwhm_array.size != 1
        or not np.all(np.isfinite(fwhm_array))
        or fwhm_array.ravel()[0] <= 0
    ):
        raise ValueError('fwhm must be a finite positive real number.')


def _is_real_numeric(array: np.ndarray) -> bool:
    """True for a numeric array whose dtype is not complex.

    A complex dtype is refused even when every imaginary part is zero, and a
    boolean array is not numeric.
    """

    return bool(np.issubdtype(array.dtype, np.number)) and not np.issubdtype(array.dtype, np.complexfloating)
