"""
Pseudomodulation of uniformly sampled spectra using the Hyde
et al. Fourier-domain algorithm. Syntax:

    output = pseudomodulation(field, spectrum, mod_amp, mod_order)

Parameters:

    field     - N-by-1 real, ordered, uniformly spaced field
                axis

    spectrum  - N-by-M spectrum matrix; rows are field samples,
                and columns are independent spectra

    mod_amp   - non-negative modulation amplitude in field units

    mod_order - modulation harmonic order: 0, 1, or 2

Outputs:

    output    - N-by-M pseudomodulated spectrum matrix

The implementation follows Eqs. 5-7 of Hyde et al., J. Magn.
Reson. 96, 1-13 (1992). After phase-sensitive detection, the
time-dependent prefactors are set to unity, leaving amplitude
factors 2i for the first harmonic, and 2 for the second harmonic.

Translated from pseudomodulation.m

MATLAB implementation author(s):

    alexey.bogdanov@weizmann.ac.il
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=pseudomodulation.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from scipy.special import jv

from spintropy import add_citation, fftdiff


@add_citation('Hyde1992', 'Fourier-domain pseudomodulation')
def pseudomodulation(
    field: np.ndarray,
    spectrum: np.ndarray,
    mod_amp: int | float | np.integer | np.floating | np.ndarray,
    mod_order: int | float | np.integer | np.floating | np.ndarray,
) -> np.ndarray:
    """Pseudomodulate a uniformly sampled spectrum in the Fourier domain.

    Parameters
    ----------
    field : np.ndarray
        Real, ordered, uniformly spaced field axis with at least three
        points, as a 1-D array or an N-by-1 column.
    spectrum : np.ndarray
        Spectrum matrix with one field sample per row and one spectrum
        per column; a 1-D array of N points is a single spectrum.
    mod_amp : float
        Non-negative finite modulation amplitude, in field units.
    mod_order : int
        Modulation harmonic order, one of 0, 1 or 2.

    Returns
    -------
    output : np.ndarray
        Pseudomodulated spectrum, the same shape as ``spectrum``. Real
        when ``spectrum`` is of a real dtype, complex otherwise.
    """

    # Check consistency
    _grumble(field, spectrum, mod_amp, mod_order)

    # Take the axis and the spectrum as arrays and the two modulation
    # parameters as plain scalars, since either may arrive as a size-one array
    field = np.atleast_1d(np.asarray(field)).ravel()
    spectrum = np.asarray(spectrum)
    mod_amp = float(np.asarray(mod_amp).ravel()[0])
    mod_order = int(np.asarray(mod_order).ravel()[0])

    # Get field grid parameters
    npts = field.size
    field_step = field[1] - field[0]

    # Build the angular frequency axis in FFT ordering
    ang_freq = np.sign(field_step) * np.real(fftdiff(1, npts, np.abs(field_step)) / 1j)
    ang_freq = np.ravel(ang_freq)

    # Convert the modulation amplitude into Bessel arguments
    bessel_arg = mod_amp * ang_freq / 2

    # Fourier transform along the field axis
    spec_ft = np.fft.fft(spectrum, n=npts, axis=0)

    # Give the Bessel arguments a trailing axis, to broadcast across the spectra
    # DIV: 5616613d5e59a0d63049d2
    if spec_ft.ndim > 1:
        bessel_arg = bessel_arg[:, np.newaxis]

    # Apply the requested pseudomodulation harmonic
    output: np.ndarray
    if mod_order == 0:
        # Zeroth harmonic
        output = np.fft.ifft(spec_ft * jv(0, bessel_arg), n=npts, axis=0)

    elif mod_order == 1:
        # First harmonic
        output = 2j * np.fft.ifft(spec_ft * jv(1, bessel_arg), n=npts, axis=0)

    elif mod_order == 2:
        # Second harmonic
        output = 2 * np.fft.ifft(spec_ft * jv(2, bessel_arg), n=npts, axis=0)

    else:
        # Unreachable, because the grumble admits only 0, 1 and 2
        # DIV: bf881617da2f3db825f635
        raise ValueError('mod_order must be 0, 1, or 2.')

    # Remove round-off imaginary parts from real input spectra
    if np.isrealobj(spectrum):
        output = np.real(output)

    return output


def _grumble(
    field: np.ndarray,
    spectrum: np.ndarray,
    mod_amp: int | float | np.integer | np.floating | np.ndarray,
    mod_order: int | float | np.integer | np.floating | np.ndarray,
) -> None:
    """Consistency enforcement for pseudomodulation."""

    # The field axis must be a non-empty dense floating-point column; the
    # sparse test comes first because np.asarray on a sparse matrix yields
    # a zero-dimensional object array rather than the matrix itself
    # DIV: c8363c4749341a95e93018
    if sps.issparse(field):
        raise ValueError('field must be a non-empty dense floating-point column vector.')
    field_arr = np.asarray(field)
    is_column = (field_arr.ndim < 2) or ((field_arr.ndim == 2) and (field_arr.shape[1] == 1))
    if (not np.issubdtype(field_arr.dtype, np.inexact)) or (field_arr.size == 0) or (not is_column):
        raise ValueError('field must be a non-empty dense floating-point column vector.')

    # A complex-typed axis is rejected even when every imaginary part is zero
    if (not np.isrealobj(field_arr)) or bool(np.any(~np.isfinite(field_arr))):
        raise ValueError('field must contain finite real numbers.')

    # Three points are the fewest from which a grid step can be verified
    npts = field_arr.size
    if npts < 3:
        raise ValueError('field must contain at least three points.')

    # The samples must sit on a uniform grid, to within npts units in the
    # last place of the largest field magnitude, in the axis's own precision
    # DIV: 581292dbfe5b71c81b1a3b
    field_flat = field_arr.ravel()
    field_ref = np.linspace(field_flat[0], field_flat[-1], npts)
    grid_tol = npts * np.spacing(np.maximum(field_flat.dtype.type(1), np.max(np.abs(field_flat))))
    if bool(np.any(np.abs(field_flat - field_ref) > grid_tol)):
        raise ValueError('field must be ordered and uniformly spaced.')

    # A flat field axis has no sweep for the modulation to move along
    if field_flat[0] == field_flat[-1]:
        raise ValueError('field must have a non-zero sweep width.')

    # The spectrum must be a non-empty dense floating-point array of at most
    # two dimensions
    if sps.issparse(spectrum):
        raise ValueError('spectrum must be a non-empty dense floating-point matrix.')
    spectrum_arr = np.asarray(spectrum)
    if (not np.issubdtype(spectrum_arr.dtype, np.inexact)) or (spectrum_arr.size == 0) or (spectrum_arr.ndim > 2):
        raise ValueError('spectrum must be a non-empty dense floating-point matrix.')

    # Non-finite spectral points would spread across the whole transform
    if bool(np.any(~np.isfinite(spectrum_arr))):
        raise ValueError('spectrum must not contain NaN or Inf values.')

    # Spectra run down the columns, one field sample per row
    if np.atleast_1d(spectrum_arr).shape[0] != npts:
        raise ValueError('spectrum must have the same number of rows as field has points.')

    # The modulation amplitude must be a finite non-negative real scalar
    mod_amp_arr = np.asarray(mod_amp)
    if (not _is_real_numeric(mod_amp_arr)) or (mod_amp_arr.size != 1):
        raise ValueError('mod_amp must be a non-negative finite real scalar.')
    mod_amp_val = mod_amp_arr.ravel()[0]
    if (not np.isfinite(mod_amp_val)) or (mod_amp_val < 0):
        raise ValueError('mod_amp must be a non-negative finite real scalar.')

    # Only the zeroth, first and second harmonics are implemented, and a NaN
    # matches none of them
    mod_order_arr = np.asarray(mod_order)
    if (not _is_real_numeric(mod_order_arr)) or (mod_order_arr.size != 1):
        raise ValueError('mod_order must be 0, 1, or 2.')
    if mod_order_arr.ravel()[0] not in (0, 1, 2):
        raise ValueError('mod_order must be 0, 1, or 2.')


def _is_real_numeric(array: np.ndarray) -> bool:
    """True for a numeric array whose dtype is not complex.

    A complex dtype is refused even when every imaginary part is zero, and a
    boolean array is not numeric.
    """

    return bool(np.issubdtype(array.dtype, np.number)) and not np.issubdtype(array.dtype, np.complexfloating)


# Assumption is the mother of all screw-ups.
#
# Internet wisdom
