"""
Time axis for IFFT with optional zero-filling. Syntax:

    t_shift, t, dt = ifft_time_axis(npts, df, zf)

Parameters:

    npts    - number of frequency-domain points

    df      - frequency interval between points, Hz

    zf      - zero-fill length added to either
              side of the frequency domain

Outputs:

    t_shift - time axis for fftshift(ifft(...))

    t       - time axis for ifft(...)

    dt      - time step between points

Translated from ifft_time_axis.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ifft_time_axis.m

"""

from __future__ import annotations

import numpy as np


def ifft_time_axis(
    npts: int | float | np.integer | np.floating | np.ndarray,
    df: int | float | np.integer | np.floating | np.ndarray,
    zf: int | float | np.integer | np.floating | np.ndarray = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Time axes and time step of an inverse FFT with optional zero-filling.

    Parameters
    ----------
    npts : int
        Number of frequency-domain points, a real integer greater than one.

    df : float
        Frequency interval between the frequency-domain points, Hz. Must be
        positive.

    zf : int, default 0
        Zero-fill length added to either side of the frequency domain, so the
        transform length is npts + 2 * zf. Must be a non-negative integer.

    Returns
    -------
    t_shift : numpy.ndarray
        Time axis for fftshift(ifft(...)), seconds, running from
        -floor(nifft/2)*dt to (ceil(nifft/2)-1)*dt.

    t : numpy.ndarray
        Time axis for ifft(...), seconds, running from zero to (nifft-1)*dt.

    dt : float
        Time step between adjacent points of either axis, seconds.
    """

    # Check consistency
    _grumble(npts, df, zf)

    # Take the arguments as plain numbers, since each may arrive as a size-one array
    npts = int(np.asarray(npts).item())
    zf = int(np.asarray(zf).item())
    df = float(np.asarray(df).item())

    # IFFT length
    nifft = npts + 2 * zf

    # Time resolution
    dt = 1 / (df * nifft)

    # Build unshifted axis
    # DIV: 794d9c13a7efc297585e36
    t = np.arange(nifft) * dt

    # Point count below zero time, in exact integers
    npts_below_zero = nifft // 2

    # Point count at and above zero time
    npts_above_zero = nifft - npts_below_zero

    # Build shifted axis
    # DIV: 794d9c13a7efc297585e36
    t_shift = np.arange(-npts_below_zero, npts_above_zero) * dt

    return t_shift, t, dt


def _grumble(
    npts: int | float | np.integer | np.floating | np.ndarray,
    df: int | float | np.integer | np.floating | np.ndarray,
    zf: int | float | np.integer | np.floating | np.ndarray,
) -> None:
    """Consistency enforcement for ifft_time_axis inputs."""

    # The frequency-domain point count must be a finite whole number above one
    npts_value = _real_scalar(npts)
    if (npts_value is None) or (not np.isfinite(npts_value)) or (npts_value != int(npts_value)) or (npts_value <= 1):
        raise ValueError('npts must be a positive real integer.')

    # The frequency interval must be a positive real scalar; there is no finiteness
    # test, and NaN <= 0 is false, so both Inf and NaN pass
    # KEEP: a64911ab09abf52b2805bd
    df_value = _real_scalar(df)
    if (df_value is None) or (df_value <= 0):
        raise ValueError('df must be a positive real scalar.')

    # The zero-fill length must be a whole number that is not negative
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
        sign clauses are left to the caller, because they differ between the
        three scalar arguments of ifft_time_axis.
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
