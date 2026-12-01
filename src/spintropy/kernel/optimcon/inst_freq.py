"""
Instantaneous frequency trajectory from a complex time-domain
signal by regularised phase differentiation. Syntax:

    freq = inst_freq(signal, dt, npoints, poly_order, amp_tol)

Parameters:

    signal - complex row or column vector
             with time-domain signal

    dt     - time step duration between
             signal points (seconds)

    npoints    - odd number of signal points in the
                 local least-squares window

    poly_order - local polynomial order used for
                 phase differentiation

    amp_tol    - fractional amplitude tolerance
                 relative to the maximum signal
                 amplitude; zero tolerance still
                 masks zero-magnitude points where
                 the phase is undefined

Outputs:

    freq   - instantaneous frequency trajec-
             tory (Hz), same size as signal
             and on the same time grid

Note: signal phase is unwrapped first and then differentiated
      by Savitzky-Golay local least-squares polynomial fits.
      This regularises numerical phase noise before the deri-
      vative is taken. Output points are set to NaN when any
      point in the local differentiation stencil is below the
      amplitude tolerance.

Translated from inst_freq.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=inst_freq.m

"""

from __future__ import annotations

import numpy as np

from spintropy import sgolaydiff


def inst_freq(
    signal: np.ndarray | list,
    dt: int | float | np.integer | np.floating,
    npoints: int | float | np.integer | np.floating,
    poly_order: int | float | np.integer | np.floating,
    amp_tol: int | float | np.integer | np.floating,
) -> np.ndarray:
    """Instantaneous frequency trajectory of a complex time-domain signal.

    Parameters
    ----------
    signal : np.ndarray
        Complex row or column vector holding the time-domain signal.
    dt : float
        Time step duration between signal points, in seconds.
    npoints : int
        Odd number of signal points in the local least-squares window.
    poly_order : int
        Local polynomial order used for the phase differentiation.
    amp_tol : float
        Fractional amplitude tolerance relative to the maximum signal
        amplitude; zero tolerance still masks zero-magnitude points
        where the phase is undefined.

    Returns
    -------
    freq : np.ndarray
        Instantaneous frequency trajectory in Hz, the same size as
        signal and on the same time grid.
    """

    # Check consistency
    _grumble(signal, dt, npoints, poly_order, amp_tol)

    # Take the scalars as plain Python numbers, since a size-one array is accepted for each
    dt = float(np.asarray(dt).reshape(-1)[0])
    npoints = int(np.asarray(npoints).reshape(-1)[0])
    poly_order = int(np.asarray(poly_order).reshape(-1)[0])
    amp_tol = float(np.asarray(amp_tol).reshape(-1)[0])

    # Input into column, walking the array column-major
    # DIV: 925652158daf5ef1063e00
    signal_arr = np.asarray(signal)
    signal_col = signal_arr.reshape(-1, 1, order='F')

    # Unwrap the phase trajectory
    # DIV: de28cfc6528bd4dfb6307b
    phase_col = np.unwrap(np.angle(signal_col), axis=0)

    # Differentiate the phase using local least-squares fits
    freq = sgolaydiff(phase_col, 1, npoints, poly_order) / (2 * np.pi * dt)

    # Set the absolute amplitude threshold
    amp_limit = amp_tol * np.max(np.abs(signal_col))

    # Preallocate the unreliable stencil mask
    nsamps = signal_col.size
    weak_stencil = np.zeros(nsamps, dtype=bool)

    # Mark stencils that contain weak signal points
    # DIV: 0c2f5a3971b64ed8a6cbe1
    win_half = (npoints - 1) // 2
    signal_mag = np.abs(signal_col).reshape(-1)
    for n in range(nsamps):
        # Select the differentiation stencil
        win_left = max(0, min(n - win_half, nsamps - npoints))
        win_idx = slice(win_left, win_left + npoints)

        # Check whether any stencil point is below threshold
        weak_stencil[n] = bool(np.any(signal_mag[win_idx] <= amp_limit))

    # Remove unreliable instantaneous frequency values
    freq[weak_stencil.reshape(freq.shape)] = np.nan

    # Shape back to input shape
    freq = freq.reshape(signal_arr.shape, order='F')

    return freq


def _grumble(
    signal: np.ndarray | list,
    dt: int | float | np.integer | np.floating,
    npoints: int | float | np.integer | np.floating,
    poly_order: int | float | np.integer | np.floating,
    amp_tol: int | float | np.integer | np.floating,
) -> None:
    """Input validation for inst_freq.

    Parameters
    ----------
    signal : np.ndarray
        Must be a non-empty complex-typed numeric vector of at least
        three finite points.
    dt : float
        Must be a positive real scalar.
    npoints : int
        Must be an odd real integer between three and the point count.
    poly_order : int
        Must be a real integer of at least one, smaller than npoints.
    amp_tol : float
        Must be a finite real scalar between zero and one.
    """

    # The signal must be a non-empty complex numeric vector; complexity is a property
    # of the dtype, so a real array is refused whatever its values
    # DIV: 472a7ce7c88e39d2cec64a
    signal_arr = np.asarray(signal)
    is_numeric = bool(np.issubdtype(signal_arr.dtype, np.number))
    is_vector = (signal_arr.ndim <= 1) or (signal_arr.ndim == 2 and 1 in signal_arr.shape)
    is_complex = bool(np.issubdtype(signal_arr.dtype, np.complexfloating))
    if (not is_numeric) or (not is_vector) or (signal_arr.size == 0) or (not is_complex):
        raise ValueError('signal must be a non-empty complex numeric vector.')

    # Three points are the fewest a local polynomial fit can be built on
    if signal_arr.size < 3:
        raise ValueError('signal must contain at least three points.')

    # isfinite tests both the real and the imaginary part of a complex number
    if np.any(~np.isfinite(signal_arr)):
        raise ValueError('signal must not contain Inf or NaN.')

    # The time step must be a positive finite real scalar
    dt_value = _real_scalar(dt)
    if (dt_value is None) or (not np.isfinite(dt_value)) or (dt_value <= 0):
        raise ValueError('dt must be a positive real scalar.')

    # The window must be a finite real integer of at least three points
    npoints_value = _real_scalar(npoints)
    if (
        (npoints_value is None)
        or (not np.isfinite(npoints_value))
        or (npoints_value != int(npoints_value))
        or (npoints_value < 3)
    ):
        raise ValueError('npoints must be a positive odd integer greater than two.')

    # The window must have a centre point
    if npoints_value % 2 != 1:
        raise ValueError('npoints must be an odd integer.')

    # The window must fit inside the signal
    if npoints_value > signal_arr.size:
        raise ValueError('npoints must not exceed the number of signal points.')

    # The local polynomial must have a first derivative to report
    poly_value = _real_scalar(poly_order)
    if (poly_value is None) or (not np.isfinite(poly_value)) or (poly_value != int(poly_value)) or (poly_value < 1):
        raise ValueError('poly_order must be a positive real integer.')

    # The local fit must not be under-determined
    if poly_value >= npoints_value:
        raise ValueError('poly_order must be smaller than npoints.')

    # The tolerance is a fraction of the largest amplitude, so it lives in [0,1]
    amp_value = _real_scalar(amp_tol)
    if (amp_value is None) or (not np.isfinite(amp_value)) or (amp_value < 0) or (amp_value > 1):
        raise ValueError('amp_tol must be a real scalar between zero and one.')


def _real_scalar(value: object) -> float | None:
    """Return a real numeric scalar as a float, None if it is not one.

    Parameters
    ----------
    value : object
        Candidate scalar, checked here to be numeric, real and of size one.
        The finiteness and integrality clauses are left to the caller,
        because they differ between the three scalar arguments of inst_freq.
    """

    # A non-numeric object is refused
    if not isinstance(value, (int, float, np.integer, np.floating, np.ndarray)):
        return None

    # Booleans, strings and objects are not numeric, and complex values are not real
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.complexfloating):
        return None

    # A size-one array counts as a scalar
    if array.size != 1:
        return None

    return float(array.reshape(-1)[0])


# Sir Isaac Newton was rigorously puritanical: when one of
# his few friends told him "a loose story about a nun", he
# ended their friendship. He is not known to have ever had
# a romantic relationship of any kind, and is believed to
# have died a virgin.
