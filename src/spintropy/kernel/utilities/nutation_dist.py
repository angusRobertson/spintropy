"""
Nutation frequency distribution from a nutation curve
measured with the same coil used for excitation and detection.

Syntax:

    freq, distr = nutation_dist(curve, dt, lam)

Parameters:

    curve  - nutation curve, a row or column vector; either
             the complex X+iY output of a quadrature receiver,
             or a real phase-corrected trace

    dt     - sampling interval in seconds

    lam    - second-derivative Tikhonov regularisation para-
             meter, a non-negative real scalar; the curve is
             normalised to unit maximum modulus and the fit-
             ting kernel is dimensionless, so lam is a dimen-
             sionless number of the order of the ratio of the
             squared Frobenius norms of the kernel and of the
             second difference matrix; zero switches the re-
             gularisation off

Outputs:

    freq   - nutation frequency grid in rad/s, a column vector

    distr  - non-negative nutation frequency density in inverse
             rad/s, normalised to unit integral over freq

Notes: when one coil both excites and detects, the reciprocity
       principle makes the detected amplitude of every isochromat
       proportional to its own nutation frequency, and only the
       sine component of the nutation is observable. The curve is
       therefore modelled as an unknown complex receiver scale
       times

          s(t)=integral(distr(freq)*freq*sin(freq*(t+t0)),d freq)

       and the reception weight is divided out, so that the
       returned density is the true nutation frequency distribu-
       tion. A real receiver scale is a valid special case, and
       a phase-corrected real trace is therefore accepted. The
       frequency support, receiver phase, and sub-sample time
       shift are selected from the supplied trace; the returned
       density is therefore a stable estimate rather than a raw
       finite-time transform. The reconstruction runs on twice
       the noise-limited support width, centred on the same band
       and clipped to the Nyquist interval, so that the margins
       of the distribution are visible rather than truncated.

Translated from nutation_dist.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=nutation_dist.m

"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import nnls


def nutation_dist(
    curve: np.ndarray,
    dt: int | float | np.integer | np.floating,
    lam: int | float | np.integer | np.floating,
) -> tuple[np.ndarray, np.ndarray]:
    """Recovers a nutation frequency distribution from a nutation curve.

    Parameters
    ----------
    curve : np.ndarray
        Nutation curve, a row or column vector; either the complex
        X+iY output of a quadrature receiver, or a real phase-
        corrected trace.

    dt : float
        Sampling interval in seconds.

    lam : float
        Second-derivative Tikhonov regularisation parameter, a
        non-negative real scalar; zero switches regularisation off.

    Returns
    -------
    freq : np.ndarray
        Nutation frequency grid in rad/s.

    distr : np.ndarray
        Non-negative nutation frequency density in inverse rad/s,
        normalised to unit integral over freq.
    """

    # Check consistency
    _grumble(curve, dt, lam)

    # Fold the input into a column
    signal = np.asarray(curve).reshape(-1, order='F').astype(complex)
    npts = signal.size
    dt = float(np.asarray(dt).reshape(-1)[0])
    lam = float(np.asarray(lam).reshape(-1)[0])
    time = np.arange(npts, dtype=float) * dt

    # Normalise the receiver gain away
    signal = signal / np.max(np.abs(signal))

    # Estimate the complex noise variance from the second difference
    diff_two = signal[2:] - 2 * signal[1:-1] + signal[:-2]
    noise_var = float(np.median(np.abs(diff_two) ** 2)) / (6 * math.log(2))
    signal_peak = float(np.max(np.abs(signal) ** 2))
    noise_var = min(noise_var, 0.05 * signal_peak)
    noise_var = max(noise_var, float(np.finfo(float).eps) * float(np.linalg.norm(signal)) ** 2 / npts)

    # Rotate the receiver phase line onto the real axis
    line_phase = np.exp(1j * np.angle(np.sum(signal**2)) / 2)
    rotated = np.real(np.conj(line_phase) * signal)

    # Apply a fade-out window for support estimation
    window = 0.5 + 0.5 * np.cos(np.pi * np.arange(npts, dtype=float) / (npts - 1))

    # Sine-transform power spectrum on a zero-filled grid
    nfft = 2 ** math.ceil(math.log2(8 * npts))
    spectrum = np.fft.fftshift(np.fft.fft(window * rotated, nfft))
    freq_axis = np.arange(-(nfft // 2), nfft - nfft // 2, dtype=float) * 2 * np.pi / (nfft * dt)
    selected = freq_axis >= 0
    selected_freq = freq_axis[selected]
    selected_power = np.imag(spectrum[selected]) ** 2

    # Locate the noise-limited spectral support
    freq_step = 2 * np.pi / (nfft * dt)
    noise_bin = noise_var * float(np.sum(window**2)) / 4
    power_cut = max(10 * noise_bin, 1e-5 * float(np.max(selected_power)))
    active = np.flatnonzero(selected_power >= power_cut)
    if active.size == 0:
        peak_idx = int(np.argmax(selected_power))
        active = np.arange(max(0, peak_idx - 2), min(selected_freq.size - 1, peak_idx + 2) + 1)
    freq_lo = max(0.0, float(selected_freq[active[0]]) - 2 * freq_step)
    freq_hi = min(math.pi / dt, float(selected_freq[active[-1]]) + 2 * freq_step)
    if freq_hi <= freq_lo:
        freq_lo = 0.0
        freq_hi = min(math.pi / dt, float(selected_freq[active[-1]]) + 4 * freq_step)
    if freq_hi <= freq_lo:
        raise ValueError('the curve does not contain a resolvable frequency range.')

    # Double the support about its centre to expose the distribution margins
    freq_mid = (freq_lo + freq_hi) / 2
    freq_span = freq_hi - freq_lo
    freq_lo = max(0.0, freq_mid - freq_span)
    freq_hi = min(math.pi / dt, freq_mid + freq_span)

    # Choose a frequency grid at approximately twice the Fourier resolution
    resolution = math.ceil((freq_hi - freq_lo) * npts * dt / (2 * math.pi))
    ngrid = min(400, max(160, 2 * resolution))
    freq = np.linspace(freq_lo, freq_hi, ngrid)

    # Second-difference regularisation matrix with clamped boundaries
    D = np.diag(np.full(ngrid, -2.0)) + np.diag(np.ones(ngrid - 1), 1) + np.diag(np.ones(ngrid - 1), -1)

    # Dimensionless reciprocity reception weight
    rec_weight = freq / freq_hi

    # Search for a small error in the time origin
    shift_grid = np.linspace(-2 * dt, 2 * dt, 9)
    best_err = np.inf
    best_shift = 0.0
    for shift in shift_grid:
        kernel = np.sin(np.outer(time + shift, freq)) * rec_weight
        _, fit_err = _fit_nutation(signal, kernel, D, lam)
        if fit_err < best_err:
            best_err = fit_err
            best_shift = float(shift)

    # Refine the best time origin on the local interval
    shift_step = float(shift_grid[1] - shift_grid[0])
    shift_grid = np.linspace(best_shift - shift_step, best_shift + shift_step, 5)
    for shift in shift_grid:
        kernel = np.sin(np.outer(time + shift, freq)) * rec_weight
        _, fit_err = _fit_nutation(signal, kernel, D, lam)
        if fit_err < best_err:
            best_err = fit_err
            best_shift = float(shift)

    # Final fit at the corrected time origin
    kernel = np.sin(np.outer(time + best_shift, freq)) * rec_weight
    best_weights, _ = _fit_nutation(signal, kernel, D, lam)

    # Convert fitted probability masses into a unit-integral density
    distr = np.maximum(best_weights, 0.0)
    distr = distr / np.trapezoid(distr, freq)

    return freq, distr


def _fit_nutation(signal: np.ndarray, kernel: np.ndarray, D: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    """Fits a non-negative regularised distribution with an unknown receiver phase.

    Parameters
    ----------
    signal : np.ndarray
        Gain-normalised complex nutation curve.

    kernel : np.ndarray
        Reciprocity-weighted sine kernel, one row per time point
        and one column per frequency grid point.

    D : np.ndarray
        Second-difference regularisation matrix.

    lam : float
        Tikhonov regularisation parameter.

    Returns
    -------
    weights : np.ndarray
        Non-negative probability masses on the frequency grid.

    fit_err : float
        Squared two-norm of the complex residual.
    """

    # Stack the data fit and the regularisation penalty
    lsq_mat = np.vstack([kernel, math.sqrt(lam) * D])
    zero_pen = np.zeros(D.shape[0])

    # Estimate the receiver phase line with a pi ambiguity
    line_phase = np.exp(1j * np.angle(np.sum(signal**2)) / 2)

    # Try both signs of the receiver phase estimate
    fit_err = math.inf
    weights: np.ndarray | None = None
    for candidate in (line_phase, -line_phase):
        # Alternate phase estimation and non-negative Tikhonov fitting
        phase = candidate
        trial_weights = np.zeros(D.shape[0])
        predicted = np.zeros(signal.size)
        for _ in range(4):
            rotated = np.real(np.conj(phase) * signal)
            trial_weights, _ = nnls(lsq_mat, np.concatenate([rotated, zero_pen]))
            predicted = kernel @ trial_weights
            overlap = np.conj(predicted) @ signal
            if abs(overlap) > 0:
                phase = overlap / abs(overlap)
            else:
                phase = candidate

        # Keep the better of the two phase branches
        trial_err = float(np.linalg.norm(phase * predicted - signal)) ** 2
        if trial_err < fit_err:
            fit_err = trial_err
            weights = trial_weights

    # Neither phase branch produced a comparable residual
    if weights is None:
        raise ValueError('the nutation curve fit did not produce a usable solution.')

    return weights, fit_err


def _grumble(
    curve: np.ndarray,
    dt: int | float | np.integer | np.floating,
    lam: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for nutation_dist inputs."""
    curve_arr = np.asarray(curve)
    is_vector = curve_arr.ndim <= 1 or (curve_arr.ndim == 2 and 1 in curve_arr.shape)
    if not np.issubdtype(curve_arr.dtype, np.number) or not is_vector or curve_arr.size == 0:
        raise ValueError('curve must be a non-empty numeric vector.')
    if curve_arr.size < 8:
        raise ValueError('curve must contain at least eight points.')
    if not np.all(np.isfinite(curve_arr)):
        raise ValueError('curve must not contain Inf or NaN.')
    if not np.any(curve_arr):
        raise ValueError('curve must not be identically zero.')
    if not _is_real_scalar(dt) or np.asarray(dt).ravel()[0] <= 0:
        raise ValueError('dt must be a positive real scalar.')
    if not _is_real_scalar(lam) or np.asarray(lam).ravel()[0] < 0:
        raise ValueError('lambda must be a non-negative real scalar.')


def _is_real_scalar(value: object) -> bool:
    """True for a finite real numeric scalar, tested for number, realness, size and finiteness in that order."""

    # A bool is not a number, and numpy hides one inside a 0-d array
    if isinstance(value, bool):
        return False
    array = np.asarray(value)
    if array.dtype == bool or not np.issubdtype(array.dtype, np.number):
        return False

    # Realness is a property of the dtype, so a complex value with a zero imaginary part is not real
    if np.issubdtype(array.dtype, np.complexfloating):
        return False

    # A scalar is any array of one element, so a 1x1x1 array is one
    return array.size == 1 and bool(np.all(np.isfinite(array)))
