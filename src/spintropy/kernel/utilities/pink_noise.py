"""
Trajectories of a real random process with a 1/f power
spectral density S(omega)=amp^2/|omega/2pi| between an infrared and an
ultraviolet cutoff, synthesised in the frequency domain: every Fourier
component within the band receives a complex Gaussian amplitude with
the variance set by the spectral density, and the inverse FFT returns
the time domain trajectory (Timmer and Koenig, Astron. Astrophys. 300,
707, 1995).

Syntax:

    trajs = pink_noise(amp, dt, npts, ntraj, f_ir, f_uv)

Parameters:

    amp    - noise amplitude, the two-sided spectral density
             is amp^2/|f| in units of [amp]^2/Hz

    dt     - sampling interval, seconds

    npts   - number of points in each trajectory

    ntraj  - number of trajectories

    f_ir   - infrared cutoff frequency, Hz, not below the
             frequency resolution 1/(npts*dt)

    f_uv   - ultraviolet cutoff frequency, Hz, not above the
             Nyquist frequency 1/(2*dt)

Outputs:

    trajs  - trajectories, [ntraj x npts] real array, the
             variance of each point is 2*amp^2*sum(1./k) over
             the synthesised bin indices k, which approaches
             2*amp^2*log(f_uv/f_ir) for bands with many bins

Note: the trajectories are periodic with the period npts*dt;
      use a duration well above 1/f_ir to avoid artefacts. The
      band must contain at least one grid frequency below the
      Nyquist frequency; the Nyquist bin itself is not synthe-
      sised because it has no independent quadrature.

Translated from pink_noise.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=pink_noise.m

"""

from __future__ import annotations

import math

import numpy as np
from spintropy import add_citation


@add_citation('Timmer1995', 'Frequency-domain 1/f noise synthesis')
def pink_noise(
    amp: int | float | np.integer | np.floating | np.ndarray,
    dt: int | float | np.integer | np.floating | np.ndarray,
    npts: int | float | np.integer | np.floating | np.ndarray,
    ntraj: int | float | np.integer | np.floating | np.ndarray,
    f_ir: int | float | np.integer | np.floating | np.ndarray,
    f_uv: int | float | np.integer | np.floating | np.ndarray,
) -> np.ndarray:
    """Synthesises real 1/f noise trajectories in the frequency domain.

    Parameters
    ----------
    amp : float
        Noise amplitude; the two-sided spectral density is amp^2/|f|
        in units of [amp]^2/Hz.

    dt : float
        Sampling interval, seconds.

    npts : int
        Number of points in each trajectory, an integer greater than 3.

    ntraj : int
        Number of trajectories, a positive integer.

    f_ir : float
        Infrared cutoff frequency, Hz, not below 1/(npts*dt).

    f_uv : float
        Ultraviolet cutoff frequency, Hz, above f_ir and not above
        the Nyquist frequency 1/(2*dt).

    Returns
    -------
    trajs : np.ndarray
        Real float64 array of shape (ntraj, npts), one trajectory per row.
    """

    # Check consistency
    _grumble(amp, dt, npts, ntraj, f_ir, f_uv)

    # Read the scalars out of their one-element spellings
    amp = float(np.asarray(amp).reshape(-1)[0])
    dt = float(np.asarray(dt).reshape(-1)[0])
    npts = int(np.asarray(npts).reshape(-1)[0])
    ntraj = int(np.asarray(ntraj).reshape(-1)[0])
    f_ir = float(np.asarray(f_ir).reshape(-1)[0])
    f_uv = float(np.asarray(f_uv).reshape(-1)[0])

    # Positive frequency bins of the grid, self-conjugate Nyquist bin excluded
    nbins = math.ceil(npts / 2) - 1
    freqs = np.arange(1, nbins + 1, dtype=float) / (npts * dt)

    # Standard deviation of the quadrature amplitudes in the band
    sigma = np.zeros(nbins)
    band = (freqs >= f_ir) & (freqs <= f_uv)
    sigma[band] = np.sqrt(2 * amp**2 / (freqs[band] * npts * dt))

    # Gaussian quadratures, placed in column-major order
    real_part = np.random.randn(ntraj * nbins).reshape((ntraj, nbins), order='F')
    imag_part = np.random.randn(ntraj * nbins).reshape((ntraj, nbins), order='F')

    # Complex Gaussian spectrum, scaled for the 1/npts normalisation of the inverse FFT
    spec = np.zeros((ntraj, npts), dtype=complex)
    spec[:, 1 : nbins + 1] = (npts / 2) * (real_part + 1j * imag_part) * sigma

    # Real trajectories from the positive frequency half
    trajs = 2 * np.real(np.fft.ifft(spec, axis=1))

    return trajs


def _grumble(
    amp: object,
    dt: object,
    npts: object,
    ntraj: object,
    f_ir: object,
    f_uv: object,
) -> None:
    """Consistency enforcement for pink_noise inputs."""

    if not _is_real_scalar(amp) or not math.isfinite(_value(amp)) or _value(amp) <= 0:
        raise ValueError('amp must be a positive finite real scalar.')
    if not _is_real_scalar(dt) or not math.isfinite(_value(dt)) or _value(dt) <= 0:
        raise ValueError('dt must be a positive finite real scalar.')
    if not _is_real_scalar(npts) or _value(npts) < 4 or _value(npts) % 1 != 0:
        raise ValueError('npts must be an integer greater than 3.')
    if not _is_real_scalar(ntraj) or _value(ntraj) < 1 or _value(ntraj) % 1 != 0:
        raise ValueError('ntraj must be a positive integer.')

    # The cutoff clauses read the grid that the clauses above have validated
    dt_val = _value(dt)
    npts_val = _value(npts)
    if not _is_real_scalar(f_ir) or not math.isfinite(_value(f_ir)) or _value(f_ir) < 1 / (npts_val * dt_val):
        raise ValueError('f_ir must be a finite real scalar not below 1/(npts*dt).')
    f_ir_val = _value(f_ir)
    if (
        not _is_real_scalar(f_uv)
        or not math.isfinite(_value(f_uv))
        or _value(f_uv) <= f_ir_val
        or _value(f_uv) > 1 / (2 * dt_val)
    ):
        raise ValueError('f_uv must be a finite real scalar between f_ir and 1/(2*dt).')
    f_uv_val = _value(f_uv)

    # The band must hold at least one grid bin below the Nyquist bin
    top_bin = min(math.floor(f_uv_val * npts_val * dt_val), math.ceil(npts_val / 2) - 1)
    bottom_bin = math.ceil(f_ir_val * npts_val * dt_val)
    if top_bin < bottom_bin:
        raise ValueError(
            'the band between f_ir and f_uv contains no frequency grid points below the Nyquist frequency.'
        )


def _is_real_scalar(value: object) -> bool:
    """True for a real numeric scalar, tested for number, realness and size in that order."""

    # A bool or text is not a number, and numpy's bool is no np.number
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.number):
        return False

    # Realness is a property of the dtype, so a complex value with a zero imaginary part is not real
    if np.issubdtype(array.dtype, np.complexfloating):
        return False

    # A scalar is any array of one element, so a 1x1x1 array is one
    return array.size == 1


def _value(value: object) -> float:
    """The single element of a value that has passed _is_real_scalar, as a Python float."""

    return float(np.asarray(value).reshape(-1)[0])
