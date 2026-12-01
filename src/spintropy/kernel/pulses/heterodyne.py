"""
Signal heterodyne from wall clock time into the rotating frame using analytic
signal demodulation: the negative frequency half of the spectrum (the counter-
rotating component), as well as the direction-ambiguous DC and Nyquist bins,
are dropped; the positive frequency half is doubled and frequency-shifted.

Syntax:

    X, Y = heterodyne(dt, signal, freq)

Parameters:

    dt         - time step in the input data, seconds

    signal     - wall clock time signal, a 1D array

    freq       - frequency to be demodulated, Hz

Outputs:

    X, Y       - in-phase and out-of-phase parts of the
                 rotating frame signal, 1D arrays

Notes: the signal must be sampled with more than two points per period of the
       frequency being demodulated; the transform is zero-phase, so sample k
       of the outputs refers to the same wall clock time as sample k of the
       input; dropping the DC bin subtracts the signal mean exactly; the
       record is treated as periodic by the FFT, and should therefore begin
       and end in dead time.

Translated from heterodyne.m

MATLAB implementation author(s):

    a.acharya@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=heterodyne.m

"""

from __future__ import annotations

import numpy as np


def heterodyne(
    dt: int | float | np.integer | np.floating,
    signal: np.ndarray,
    freq: int | float | np.integer | np.floating,
) -> tuple[np.ndarray, np.ndarray]:
    """Heterodyne a wall-clock signal into the rotating frame.

    Parameters
    ----------
    dt : float
        Time step in seconds.
    signal : np.ndarray
        Real 1D wall-clock time signal.
    freq : float
        Frequency to be demodulated, Hz.

    Returns
    -------
    X : np.ndarray
        In-phase component of the rotating frame signal.
    Y : np.ndarray
        Out-of-phase component of the rotating frame signal.
    """

    # Check consistency
    _grumble(dt, signal, freq)

    # Build time grid
    npts = signal.size
    time_grid = dt * np.arange(npts, dtype=float)

    # One-sided spectral mask, DC and Nyquist bins dropped
    mask = np.zeros(npts)
    mask[1 : int(np.ceil(npts / 2))] = 2.0

    # Demodulate the analytic signal into the rotating frame
    demodulated = np.fft.ifft(mask * np.fft.fft(signal)) * np.exp(-2j * np.pi * freq * time_grid)

    # In-phase and out-of-phase components
    X = np.ascontiguousarray(demodulated.real)
    Y = np.ascontiguousarray(-demodulated.imag)

    return X, Y


def _grumble(
    dt: int | float | np.integer | np.floating, signal: np.ndarray, freq: int | float | np.integer | np.floating
) -> None:
    """Input validation for heterodyne."""

    if not np.isscalar(dt) or not np.isreal(dt) or not np.isfinite(dt) or dt <= 0:
        raise ValueError('dt must be a finite positive real number.')

    if not isinstance(signal, np.ndarray) or not np.isrealobj(signal) or signal.ndim != 1:
        raise ValueError('signal must be a real 1D numpy array.')

    if not np.isscalar(freq) or not np.isreal(freq) or not np.isfinite(freq):
        raise ValueError('freq must be a finite real number.')

    if freq != 0 and (2.0 * dt) >= (1.0 / abs(freq)):
        raise ValueError('the carrier must be sampled with more than two points per period.')
