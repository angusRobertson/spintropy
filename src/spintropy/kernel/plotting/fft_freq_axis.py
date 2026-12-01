"""
Frequency axis for FFT with optional zero-filling. Syntax:

    f_shift, f, df = fft_freq_axis(npts, dt, zf)

Parameters:

    npts    - number of acquired time-domain points

    dt      - time step between points

    zf      - zero-fill length added to time domain

Outputs:

    f_shift - frequency axis for fftshift(fft(...))

    f       - frequency axis for fft(...)

    df      - frequency resolution

Translated from fft_freq_axis.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=fft_freq_axis.m

"""

from __future__ import annotations

import numpy as np


def fft_freq_axis(
    npts: int | float | np.integer | np.floating | np.ndarray,
    dt: int | float | np.integer | np.floating | np.ndarray,
    zf: int | float | np.integer | np.floating | np.ndarray = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Frequency axes for a zero-filled FFT of a uniformly sampled signal.

    Parameters
    ----------
    npts : int
        Number of acquired time-domain points, greater than one. A size-one
        array is accepted.

    dt : float
        Time step between the acquired points, a positive real scalar.

    zf : int, optional
        Zero-fill length added to the time domain, a non-negative integer.
        Defaults to zero.

    Returns
    -------
    f_shift : numpy.ndarray
        Frequency axis matching fftshift(fft(...)), running from the most
        negative frequency up to the highest positive one.

    f : numpy.ndarray
        Frequency axis matching fft(...), running from zero upwards with
        the negative frequencies folded onto the top half.

    df : float
        Frequency resolution, the spacing between neighbouring points of
        either axis.
    """

    # Check consistency
    _grumble(npts, dt, zf)

    # Take the arguments as plain numbers, since each may arrive as a size-one array
    npts_value = int(np.asarray(npts).reshape(-1)[0])
    dt_value = float(np.asarray(dt).reshape(-1)[0])
    zf_value = int(np.asarray(zf).reshape(-1)[0])

    # FFT length
    nfft = npts_value + zf_value

    # Sampling frequency
    sfreq = 1 / dt_value

    # Frequency resolution
    df = sfreq / nfft

    # Build unshifted axis
    # DIV: 4aab227f1750a4d0e50a18
    f = np.arange(nfft) * df

    # Point counts either side of zero: nfft // 2 negative frequencies, the rest non-negative
    n_neg_freqs = nfft // 2
    n_nonneg_freqs = nfft - n_neg_freqs

    # Build shifted axis
    # DIV: 4aab227f1750a4d0e50a18
    f_shift = np.arange(-n_neg_freqs, n_nonneg_freqs) * df

    return f_shift, f, df


def _grumble(
    npts: int | float | np.integer | np.floating | np.ndarray,
    dt: int | float | np.integer | np.floating | np.ndarray,
    zf: int | float | np.integer | np.floating | np.ndarray,
) -> None:
    """Input validation for fft_freq_axis.

    Parameters
    ----------
    npts : int
        Must be a real integer scalar greater than one.

    dt : float
        Must be a positive real scalar.

    zf : int
        Must be a non-negative real integer scalar.
    """

    # The point count must be a real numeric scalar holding a finite whole number greater than one
    npts_value = _real_scalar(npts)
    if (npts_value is None) or (not np.isfinite(npts_value)) or (npts_value != int(npts_value)) or (npts_value <= 1):
        raise ValueError('npts must be a positive real integer.')

    # The time step must be a positive real scalar, and is not tested for finiteness
    # KEEP: ae2e0f2d03290c55368c34
    dt_value = _real_scalar(dt)
    if (dt_value is None) or (dt_value <= 0):
        raise ValueError('dt must be a positive real scalar.')

    # The zero-fill length must be a real numeric scalar holding a
    # non-negative whole number, non-finite values failing as above
    zf_value = _real_scalar(zf)
    if (zf_value is None) or (not np.isfinite(zf_value)) or (zf_value != int(zf_value)) or (zf_value < 0):
        raise ValueError('zf must be a non-negative real integer.')


def _real_scalar(value: object) -> float | None:
    """Return a real numeric scalar as a float, None if it is not one.

    Parameters
    ----------
    value : object
        Candidate value, which must be numeric, real and hold a single
        element, all three of which are tested here. The finiteness, integrality and
        range clauses are left to the caller, because they differ between the
        three arguments of fft_freq_axis.
    """

    # A non-numeric object is refused
    if not isinstance(value, (int, float, np.integer, np.floating, np.ndarray)):
        return None

    # The dtype must be numeric and not complex, whatever the values
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.complexfloating):
        return None

    # A size-one array counts as a scalar
    if array.size != 1:
        return None

    return float(array.reshape(-1)[0])


# All albatrosses live in the southern hemisphere - except
# one. 'Albie', or 'Albert', is believed to have made a na-
# vigational error in around 2014 and has since been living
# in Europe, dividing his time between Germany, Yorkshire
# coast and the east coast of Scotland, where he tends to
# hang out with gannets.
#
# The Spectator
