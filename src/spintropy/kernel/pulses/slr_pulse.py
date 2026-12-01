"""
Shinnar-Le Roux linear-phase selective excitation pulse. Syntax:

    Cx, Cy, durs, amps, phis = slr_pulse(npts, dur, tbw, flip_angle,
                                         pass_rip, stop_rip)

Parameters:

      npts - even number of piecewise-constant pulse slices

       dur - total pulse duration, seconds

       tbw - time-bandwidth product, defined as the pulse
             duration times the nominal full passband width

flip_angle - on-resonance flip angle between zero and pi/2,
             radians

  pass_rip - 90-degree excitation passband ripple target used
             in the prototype design, dimensionless

  stop_rip - 90-degree excitation stopband ripple target used
             in the prototype design, dimensionless

Outputs:

        Cx - X control amplitudes, rad/s, npts-element vector

        Cy - Y control amplitudes, rad/s, npts-element vector

      durs - pulse slice durations, seconds, npts-element vector

      amps - RF amplitudes, rad/s, npts-element vector

      phis - RF phases, radians, npts-element vector

The beta polynomial is obtained by continuous weighted least squares
in a linear-phase cosine basis. The complementary minimum-phase alpha
polynomial and the RF waveform are then obtained by the inverse SLR
transform. The ripple arguments enter the excitation-pulse transform
and the transition-width estimate of Pauly et al.; they are design
targets rather than guaranteed minimax error bounds.
For flip angles below pi/2, they do not specify angle-independent
magnetisation error bounds.

The output controls are calibrated for Spinach propagation under
exp(-1i*H*t) and may be passed directly to shaped_pulse_xy().

J. Pauly, P. Le Roux, D. Nishimura, and A. Macovski,
IEEE Transactions on Medical Imaging 10(1), 53-65 (1991),
https://doi.org/10.1109/42.75611

Translated from slr_pulse.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=slr_pulse.m

"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import scipy.linalg as sla
from scipy.integrate import quad_vec
from spintropy import add_citation


@add_citation('Pauly1991', 'Shinnar-Le Roux pulse design')
def slr_pulse(
    npts: int | float | np.integer | np.floating | np.ndarray,
    dur: int | float | np.integer | np.floating | np.ndarray,
    tbw: int | float | np.integer | np.floating | np.ndarray,
    flip_angle: int | float | np.integer | np.floating | np.ndarray,
    pass_rip: int | float | np.integer | np.floating | np.ndarray,
    stop_rip: int | float | np.integer | np.floating | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shinnar-Le Roux linear-phase selective excitation pulse.

    Returns the five waveform coordinates as 1-D arrays of npts elements
    each: the Cartesian controls, the slice durations, and the polar
    amplitudes and phases.

    Parameters
    ----------
    npts : int
        Even number of piecewise-constant pulse slices, at least two.
    dur : float
        Total pulse duration, seconds.
    tbw : float
        Time-bandwidth product, dimensionless.
    flip_angle : float
        On-resonance flip angle, radians, in (0, pi/2].
    pass_rip : float
        Passband ripple design target, in (0, 1).
    stop_rip : float
        Stopband ripple design target, in (0, 1).

    Returns
    -------
    Cx, Cy : np.ndarray
        Cartesian control amplitudes, rad/s.
    durs : np.ndarray
        Slice durations, seconds.
    amps, phis : np.ndarray
        Polar amplitudes, rad/s, and phases, radians.
    """

    # Check consistency
    _grumble(npts, dur, tbw, flip_angle, pass_rip, stop_rip)

    # Take the arguments as plain scalars, so that a size-one array never
    # reaches the array arithmetic and the slicing below
    # DIV: 682e34454f7373d1030bc8
    npts = int(np.asarray(npts).item())
    dur = float(np.asarray(dur).item())
    tbw = float(np.asarray(tbw).item())
    flip_angle = float(np.asarray(flip_angle).item())
    pass_rip = float(np.asarray(pass_rip).item())
    stop_rip = float(np.asarray(stop_rip).item())

    # Convert 90-degree excitation-profile targets into beta targets
    beta_pass = np.sqrt(pass_rip / 2)
    beta_stop = stop_rip / np.sqrt(2)
    beta_scale = np.sin(flip_angle / 2)

    # Estimate the transition width using the Pauly relation
    log_pass = np.log10(beta_pass)
    log_stop = np.log10(beta_stop)
    trans_measure = (5.309e-3 * log_pass**2 + 7.114e-2 * log_pass - 4.761e-1) * log_stop + (
        -2.66e-3 * log_pass**2 - 5.941e-1 * log_pass - 4.278e-1
    )
    pass_edge = (tbw - trans_measure) / npts
    stop_edge = (tbw + trans_measure) / npts

    # Reject filter specifications that do not fit below Nyquist
    if (pass_edge <= 0) or (pass_edge >= stop_edge) or (stop_edge >= 1):
        raise ValueError('the specified sampling, bandwidth, and ripples do not produce a valid transition band.')

    # Build the continuous least-squares system
    orders = np.arange(npts // 2) + 0.5
    pass_lim = np.pi * pass_edge
    stop_lim = np.pi * stop_edge
    basis_fun = lambda x: np.cos(x * orders)
    stop_weight = beta_pass / beta_stop

    # The Gram integrand is the outer product of the basis with itself
    gram_integrand = lambda x: np.outer(basis_fun(x), basis_fun(x))
    gram = _integral(gram_integrand, 0.0, pass_lim) + stop_weight * _integral(gram_integrand, stop_lim, np.pi)
    moment = _integral(basis_fun, 0.0, pass_lim)

    # Solve for the linear-phase beta polynomial
    # DIV: 454bcf1f3625dde2d3b50b
    cos_coeff = sla.cho_solve(sla.cho_factor((gram + gram.conj().T) / 2), moment)
    left_half = cos_coeff[::-1] / 2
    beta = np.concatenate((left_half, left_half[::-1]))

    # Set the beta-polynomial centre response to the requested flip
    centre_resp = np.sum(beta)
    if np.abs(centre_resp) <= np.spacing(np.linalg.norm(beta, 1)):
        raise ValueError('the SLR least-squares filter has zero centre response.')
    beta = (beta_scale / centre_resp) * beta

    # Sample the beta response on an oversampled Fourier grid, sixteen times the
    # next power of two at or above npts, the exponent taken on the integer itself
    # DIV: af1da044cf4814f05669ef
    fft_len = 2 ** ((npts - 1).bit_length() + 4)
    beta_pad = np.zeros(fft_len)
    beta_pad[:npts] = beta
    beta_resp = np.fft.fft(beta_pad)
    resp_peak = np.max(np.abs(beta_resp))

    # Require a strictly positive complementary spectrum
    if resp_peak >= 1:
        raise ValueError('the requested SLR beta response reaches or exceeds unit magnitude.')
    complement = 1 - np.abs(beta_resp) ** 2
    if np.any(complement <= 0):
        raise ValueError('the SLR complementary spectrum is not positive.')

    # Obtain the minimum-phase complementary response by cepstral factorisation
    alpha_mag = np.sqrt(complement)
    log_spec = np.fft.fft(np.log(alpha_mag))
    log_spec[1 : fft_len // 2] = 2 * log_spec[1 : fft_len // 2]
    log_spec[fft_len // 2 + 1 :] = 0
    alpha_resp = np.exp(np.fft.ifft(log_spec))
    alpha_poly = np.fft.fft(alpha_resp) / fft_len
    alpha = alpha_poly[:npts][::-1]

    # Remove one Cayley-Klein rotation at a time; alpha and beta both hold
    # slice_idx+1 coefficients at the top of each pass, so the element read is the last
    # DIV: 2ce8b979c919e4bff66444
    rf_angles = np.zeros(npts, dtype=complex)
    for slice_idx in range(npts - 1, -1, -1):
        # Refuse a leading alpha coefficient that cannot be divided by
        if np.abs(alpha[slice_idx]) <= np.spacing(np.linalg.norm(alpha, np.inf)):
            raise ValueError('the inverse SLR recursion encountered a singular alpha coefficient.')

        # Half-angle Cayley-Klein parameters of the slice rotation
        ratio = beta[slice_idx] / alpha[slice_idx]
        cos_half = 1 / np.hypot(1, np.abs(ratio))
        sin_half = np.conj(cos_half * ratio)
        sin_size = np.abs(sin_half)

        # Complex rotation angle, zero when the slice does not rotate
        if sin_size == 0:
            rf_angles[slice_idx] = 0
        else:
            rf_angles[slice_idx] = 2 * np.arctan2(sin_size, cos_half) * sin_half / sin_size

        # Deflate the polynomial pair by one slice
        if slice_idx > 0:
            prev_alpha = cos_half * alpha + sin_half * beta
            prev_beta = -np.conj(sin_half) * alpha + cos_half * beta
            alpha = prev_alpha[1 : slice_idx + 1]
            beta = prev_beta[:slice_idx]

    # Convert per-slice rotations into Spinach control amplitudes
    slice_dur = dur / npts
    rf_ctrl = rf_angles / slice_dur
    if np.any(~np.isfinite(rf_ctrl)):
        raise ValueError('the inverse SLR transform produced non-finite controls.')

    # Return Cartesian, timing, and polar waveform coordinates
    # DIV: 5f2598a722323ec2d3cd6c
    Cx = np.real(rf_ctrl).copy()
    Cy = np.imag(rf_ctrl).copy()
    durs = slice_dur * np.ones(npts)
    amps = np.abs(rf_ctrl)
    phis = np.angle(rf_ctrl)

    return Cx, Cy, durs, amps, phis


def _integral(
    integrand: Callable[[float], np.ndarray],
    lower: int | float | np.integer | np.floating,
    upper: int | float | np.integer | np.floating,
) -> np.ndarray:
    """Array-valued adaptive quadrature of an integrand between two limits.

    The interval is subdivided once for the whole array, and the stop is on
    a norm of the elementwise error estimate. The tolerances, AbsTol 1e-10
    and RelTol 1e-6, are named here rather than left to the SciPy defaults,
    which are tighter.
    """

    # Only the integral itself is wanted, not the error estimate
    # DIV: 78060a8650cbf18d9fc25f
    value, _ = quad_vec(integrand, lower, upper, epsabs=1e-10, epsrel=1e-6, norm='max')

    return value


def _grumble(
    npts: int | float | np.integer | np.floating | np.ndarray,
    dur: int | float | np.integer | np.floating | np.ndarray,
    tbw: int | float | np.integer | np.floating | np.ndarray,
    flip_angle: int | float | np.integer | np.floating | np.ndarray,
    pass_rip: int | float | np.integer | np.floating | np.ndarray,
    stop_rip: int | float | np.integer | np.floating | np.ndarray,
) -> None:
    """Consistency enforcement for slr_pulse inputs."""

    # Number of slices, checked by VALUE: a whole-number float passes, and a
    # non-finite or a fractional argument fails
    npts_val = _real_scalar(npts)
    if npts_val is None or not np.isfinite(npts_val) or npts_val < 2 or np.mod(npts_val, 2) != 0:
        raise ValueError('npts must be a finite positive even integer.')

    # Pulse duration
    dur_val = _real_scalar(dur)
    if dur_val is None or not np.isfinite(dur_val) or dur_val <= 0:
        raise ValueError('dur must be a finite positive real scalar.')

    # Time-bandwidth product
    tbw_val = _real_scalar(tbw)
    if tbw_val is None or not np.isfinite(tbw_val) or tbw_val <= 0:
        raise ValueError('tbw must be a finite positive real scalar.')

    # On-resonance flip angle
    flip_val = _real_scalar(flip_angle)
    if flip_val is None or not np.isfinite(flip_val) or flip_val <= 0 or flip_val > np.pi / 2:
        raise ValueError('flip_angle must be a finite real scalar between zero and pi/2.')

    # Passband ripple design target
    pass_val = _real_scalar(pass_rip)
    if pass_val is None or not np.isfinite(pass_val) or pass_val <= 0 or pass_val >= 1:
        raise ValueError('pass_rip must be a finite real scalar strictly between zero and one.')

    # Stopband ripple design target
    stop_val = _real_scalar(stop_rip)
    if stop_val is None or not np.isfinite(stop_val) or stop_val <= 0 or stop_val >= 1:
        raise ValueError('stop_rip must be a finite real scalar strictly between zero and one.')


def _real_scalar(value: object) -> float | None:
    """Value of a real numeric scalar, or None when there is not one.

    Being numeric and being real are properties of the TYPE, so a boolean and
    a complex-typed argument both fail even when the value looks numeric and
    real, and a size-one array passes as a scalar.
    """

    # Nothing but a number or a size-one array can be a scalar
    if not isinstance(value, (int, float, np.integer, np.floating, np.ndarray)):
        return None
    array = np.asarray(value)
    if array.size != 1:
        return None

    # A boolean dtype is not numeric, and a complex dtype is not real
    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.complexfloating):
        return None

    return float(array.item())
