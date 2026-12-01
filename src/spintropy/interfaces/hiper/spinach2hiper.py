"""
Exports phase-modulated optimal control waveforms into the
format expected by Graham Smith's HiPER instrument. Syntax:

    spinach2hiper(file_name, amp, phi, off, dt)

Parameters:

    file_name  - CSV file name, a character string
                 without the extension

    amp        - a vector of amplitudes

    phi        - a vector of phases in radians

    off        - transmitter offset in Hz

    dt         - waveform slice duration, seconds

Outputs:

    this function writes a file

Note: in practice, try both positive and negative pha-
      ses - some instruments count phases clockwise,
      others counterclockwise.

Translated from spinach2hiper.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=spinach2hiper.m

"""

from __future__ import annotations


import csv
import numpy as np


def spinach2hiper(
    file_name: str,
    amp: np.ndarray,
    phi: np.ndarray,
    off: int | float | np.integer | np.floating,
    dt: int | float | np.integer | np.floating,
) -> None:
    """Export an amplitude- and phase-modulated waveform to HiPER CSV format.

    Parameters
    ----------
    file_name : str
        CSV file name (without extension).
    amp : np.ndarray
        Vector of amplitudes, one per waveform slice.
    phi : np.ndarray
        Vector of phases in radians.
    off : float
        Transmitter offset in Hz.
    dt : float
        Waveform slice duration in seconds.
    """

    # Check consistency
    _grumble(file_name, amp, phi, off, dt)

    phi = np.asarray(phi, dtype=float).ravel()
    amp = np.asarray(amp, dtype=float).ravel()
    npts = len(phi)

    # Convert and wrap phases to degrees [0, 360)
    phi_deg = np.mod(np.degrees(phi), 360.0)

    # Slice timing in ns and offsets in MHz
    off_mhz = 1e-6 * off * np.ones(npts)
    dt_ns = 1e9 * dt * np.ones(npts)
    times = np.cumsum(dt_ns) - dt_ns

    # Export the table into a CSV file
    with open(file_name + '.csv', 'w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['time_ns', 'freq_MHz', 'phase_deg', 'amplitude'])
        for k in range(npts):
            writer.writerow([format(value, '.15g') for value in (times[k], off_mhz[k], phi_deg[k], amp[k])])


def _grumble(
    file_name: str,
    amp: np.ndarray,
    phi: np.ndarray,
    off: int | float | np.integer | np.floating,
    dt: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for spinach2hiper."""

    if not isinstance(file_name, str):
        raise ValueError('file_name must be a character string.')

    amp_arr = np.asarray(amp)
    if not _is_finite_real_vector(amp_arr):
        raise ValueError('amp must be a finite real vector.')

    phi_arr = np.asarray(phi)
    if not _is_finite_real_vector(phi_arr):
        raise ValueError('phi must be a finite real vector.')

    if amp_arr.size != phi_arr.size:
        raise ValueError('amp and phi must have the same number of elements.')

    if not _is_finite_real_scalar(off):
        raise ValueError('off must be a finite real scalar.')

    if not _is_finite_real_scalar(dt) or dt <= 0:
        raise ValueError('dt must be a positive finite real scalar.')


def _is_finite_real_vector(x: np.ndarray) -> bool:
    """True for a non-empty, finite, real numeric vector."""

    # A vector is 1-D, or 2-D with a single row or column
    is_vector = x.ndim == 1 or (x.ndim == 2 and 1 in x.shape)
    if not is_vector or x.size == 0:
        return False
    if not np.issubdtype(x.dtype, np.number) or np.issubdtype(x.dtype, np.complexfloating):
        return False
    return bool(np.all(np.isfinite(x)))


def _is_finite_real_scalar(x: object) -> bool:
    """True for a finite, real numeric scalar that is not a boolean."""

    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        return False
    return bool(np.isfinite(x))
