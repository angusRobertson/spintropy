"""
Normalised damped harmonic oscillator response function in magnetic
resonance notation. This is the standard shape of a phonon band: a
resonance at the natural frequency of the oscillator, broadened by
damping, and vanishing quadratically at zero frequency, which a
Lorentzian centred at the same place does not do. In the weak damping
limit the function tends to a Lorentzian of the same width. Evaluation
uses frequencies scaled by nat_freq to avoid intermediate overflow in
single precision. Syntax:

    y = dhofun(x, nat_freq, fwhm)

Parameters:

    x        - argument values, a real array of any dimension;
               the function is zero at non-positive arguments

    nat_freq - natural frequency of the undamped oscillator, a
               positive real scalar, in the same units as x; the
               maximum of the function sits exactly here

    fwhm     - damping rate of the oscillator, a positive real
               scalar, in the same units as x; for this response
               function it is exactly the full width at half-
               maximum, at any damping

Outputs:

    y        - function values at the points specified in x, an
               array of the same size and type as x, normalised
               to unit integral over positive arguments

Translated from dhofun.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=dhofun.m

"""

from __future__ import annotations

import numpy as np


def dhofun(
    x: np.ndarray,
    nat_freq: int | float | np.integer | np.floating | np.ndarray,
    fwhm: int | float | np.integer | np.floating | np.ndarray,
) -> np.ndarray:
    """Normalised damped harmonic oscillator response function.

    Parameters
    ----------
    x : np.ndarray
        Argument values; the function is zero at non-positive arguments.
    nat_freq : float
        Natural frequency of the undamped oscillator, positive.
    fwhm : float
        Damping rate, which is exactly the full width at half-maximum.

    Returns
    -------
    np.ndarray
        Function values, same shape as x, of unit integral over
        positive arguments.
    """

    # Check consistency
    _grumble(x, nat_freq, fwhm)

    # Work in the floating point precision of the argument array
    x = np.asarray(x)
    dtype = x.dtype if np.issubdtype(x.dtype, np.floating) else np.dtype(np.float64)
    x = x.astype(dtype, copy=False)

    # The response function only lives at positive frequencies
    y = np.zeros(x.shape, dtype=dtype)
    pos_args = x > 0
    arg = x[pos_args]

    # Narrow the scalar parameters to the working precision, reading a size-1 array as its one element
    nat_freq = dtype.type(np.asarray(nat_freq).ravel()[0])
    fwhm = dtype.type(np.asarray(fwhm).ravel()[0])

    # Compute the response in reduced frequency units
    rel_freq = arg / nat_freq
    rel_fwhm = fwhm / nat_freq
    y[pos_args] = (
        (2 * rel_fwhm / (np.pi * nat_freq)) * (rel_freq**2) / ((rel_freq**2 - 1) ** 2 + (rel_fwhm * rel_freq) ** 2)
    )

    return y


def _grumble(
    x: np.ndarray,
    nat_freq: int | float | np.integer | np.floating | np.ndarray,
    fwhm: int | float | np.integer | np.floating | np.ndarray,
) -> None:
    """Consistency enforcement for dhofun inputs."""

    x_arr = np.asarray(x)
    if not _is_real_numeric(x_arr):
        raise ValueError('x must be an array of real numbers.')
    nat_freq_val = np.asarray(nat_freq)
    if (
        not _is_real_numeric(nat_freq_val)
        or nat_freq_val.size != 1
        or not np.all(np.isfinite(nat_freq_val))
        or nat_freq_val.ravel()[0] <= 0
    ):
        raise ValueError('nat_freq must be a finite positive real scalar.')
    fwhm_val = np.asarray(fwhm)
    if (
        not _is_real_numeric(fwhm_val)
        or fwhm_val.size != 1
        or not np.all(np.isfinite(fwhm_val))
        or fwhm_val.ravel()[0] <= 0
    ):
        raise ValueError('fwhm must be a finite positive real scalar.')


def _is_real_numeric(array: np.ndarray) -> bool:
    """True for a numeric array whose dtype is not complex.

    A complex dtype is refused even when every imaginary part is zero, and a
    boolean array is not numeric.
    """

    return bool(np.issubdtype(array.dtype, np.number)) and not np.issubdtype(array.dtype, np.complexfloating)
