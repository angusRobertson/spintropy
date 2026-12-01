"""
RLC circuit response calculation - converts a waveform from the
ideal shape emitted by the instrument into the shape that comes
out of the RLC circuit of the probe.

Syntax:

    X, Y, dt = restrans(X_user, Y_user, dt_user, omega, Q, model,
                        up_factor, diagnostic_plot=False)

Parameters:

    X_user    - in-phase part of the rotating frame
                pulse waveform, a 1D array of real numbers

    Y_user    - out-of-phase part of the rotating
                frame pulse waveform, a 1D array of
                real numbers

    dt_user   - time slice duration, seconds

    omega     - RLC circuit resonance frequency in
                radians per second, a real number

    Q         - RLC circuit quality factor, a real
                positive number

    model     - input signal model, use 'pwc' for
                piecewise-constant, and 'pwl' for
                piecewise-linear input; time shift
                compensation for piecewise-linear
                is requested by 'pwl_tsc'

    up_factor - the output waveform will have more
                discretisation points than the in-
                put waveform by this factor, about
                100 is a safe guess

    diagnostic_plot - keyword, whether to plot the user's,
                the input and the output waveforms into
                the current axes, False by default

Outputs:

    X        - in-phase part of the rotating frame
               pulse waveform distorted by the RLC
               response, a 1D array of real numbers

    Y        - out-of-phase part of the rotating
               frame pulse waveform distorted by
               the RLC response, a 1D array of
               real numbers

    dt       - slice duration in the distorted wave-
               form, seconds

Translated from restrans.m

MATLAB implementation author(s):

    u.rasulov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=restrans.m

"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import lsim, TransferFunction, sosfiltfilt

from spintropy import kgrid, klegend, kxlabel, kylabel, mlinspace
from spintropy.matlab.interp1_nearest import interp1_nearest

# Second-order sections of the heterodyne lowpass filter: an order-5 elliptic design,
# Fpass 1 Hz and Fstop 2.829 Hz at Fs 64 Hz, 0.1 dB passband ripple and 60 dB stopband
# attenuation, held as a constant because the design takes no runtime input
# KEEP: 8e0a1fb63b96e4bcfd9013
_LOWPASS_SOS = np.array(
    [
        [0.15036605955249741, -0.29417977375679849, 0.15036605955249741, 1.0, -1.9617641127457282, 0.97290250326017702],
        [
            0.062174983055532755,
            -0.11786684225894593,
            0.062174983055532755,
            1.0,
            -1.9126584575074594,
            0.91914158135957913,
        ],
        [0.047746976718421347, 0.047746976718421347, 0.0, 1.0, -0.94382407756568543, 0.0],
    ]
)

# Edge-transient padding length for this filter, 3*(nb-1) on the order-5 transfer function
# KEEP: 8e0a1fb63b96e4bcfd9013
_LOWPASS_PADLEN = 15


def _lowpass(signal: np.ndarray) -> np.ndarray:
    """Zero-phase lowpass of a signal through the constant filter above.

    The sections are filtered forward and backward one at a time, rather
    than as one cascade, which gives a different answer at the edges.
    KEEP: 8e0a1fb63b96e4bcfd9013
    """
    out = np.asarray(signal, dtype=float)
    for section in _LOWPASS_SOS:
        out = sosfiltfilt(section.reshape(1, 6), out, padlen=_LOWPASS_PADLEN)
    return out


# KEEP: b0d51c40088b1e264449db
def _nearest(knots: np.ndarray, values: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """Nearest-neighbour interpolation of values at ascending knots, with the end values outside them.

    The .m's interp1(knots,values,queries,'nearest','extrap'): each query takes
    the value of the knot nearer to it, and of the upper knot when the two are
    as near, and a query below the first knot or above the last takes the value
    of that knot. At least two knots are needed.
    """

    # MATLAB's nearest-neighbour rule, with the end values outside the knots
    return interp1_nearest(knots, values, queries, 'extrap')


def restrans(
    X_user: np.ndarray,
    Y_user: np.ndarray,
    dt_user: int | float | np.integer | np.floating,
    omega: int | float | np.integer | np.floating,
    Q: int | float | np.integer | np.floating,
    model: str,
    up_factor: int | float | np.integer | np.floating,
    *,
    diagnostic_plot: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """RLC circuit response calculation for probe waveform distortion.

    Parameters
    ----------
    X_user : np.ndarray
        In-phase rotating frame waveform, 1D real array.
    Y_user : np.ndarray
        Out-of-phase rotating frame waveform, 1D real array.
    dt_user : float
        Time slice duration in seconds.
    omega : float
        RLC circuit resonance frequency in rad/s.
    Q : float
        RLC circuit quality factor.
    model : str
        Signal model: 'pwc', 'pwl', or 'pwl_tsc'.
    up_factor : float
        Output oversampling factor relative to input.
    diagnostic_plot : bool
        Whether to plot the waveforms into the current axes.

    Returns
    -------
    X : np.ndarray
        Distorted in-phase waveform.
    Y : np.ndarray
        Distorted out-of-phase waveform.
    dt : float
        Slice duration in distorted waveform.
    """

    # Check consistency
    _grumble(X_user, Y_user, dt_user, omega, Q, model, up_factor, diagnostic_plot)

    # 16 x Nyquist oversampling
    dt = np.pi / (16.0 * omega)

    # Signal model
    if model == 'pwc':
        # Assume that the user has slice midpoints
        nslices = X_user.size
        tmax = nslices * dt_user
        user_time_grid = dt_user * (np.cumsum(np.ones(nslices)) - 0.5)

        # Time grid required by the RLC circuit
        # KEEP: 4033f82ab79432784b5a00
        n_circuit = int(np.floor(tmax / dt + 1))
        circuit_time_grid = mlinspace(0, tmax, n_circuit)

        # Interpolate user waveform onto RLC circuit time grid
        X0 = _nearest(user_time_grid, X_user, circuit_time_grid)
        Y0 = _nearest(user_time_grid, Y_user, circuit_time_grid)

    elif model in ('pwl', 'pwl_tsc'):
        # Assume that the user has slice edges
        nslices = X_user.size - 1
        tmax = nslices * dt_user
        user_time_grid = np.linspace(0, tmax, nslices + 1)

        # Time grid required by the RLC circuit
        n_circuit = int(np.floor(tmax / dt + 1))
        circuit_time_grid = np.linspace(0, tmax, n_circuit)

        # Interpolate user waveform onto RLC circuit time grid
        X0 = interp1d(user_time_grid, X_user, kind='linear')(circuit_time_grid)
        Y0 = interp1d(user_time_grid, Y_user, kind='linear')(circuit_time_grid)

    else:
        # Complain and bomb out
        raise ValueError('unknown signal model.')

    # Fancy colour palette
    rgb_rd = np.array([0.8500, 0.3250, 0.0980])
    rgb_bd = np.array([0.0000, 0.4470, 0.7410])
    rgb_rb = (rgb_rd + 1) / np.max(rgb_rd + 1)
    rgb_bb = (rgb_bd + 1) / np.max(rgb_bd + 1)

    # Diagnostic plotting if requested
    # DIV: 862a3239a09c4a0f00172e
    if diagnostic_plot:
        plt.plot(user_time_grid, X_user, '.', color=rgb_rb)
        plt.plot(user_time_grid, Y_user, '.', color=rgb_bb)
        plt.plot(circuit_time_grid, X0, '-', color=rgb_rb)
        plt.plot(circuit_time_grid, Y0, '-', color=rgb_bb)

    # Generate wall clock input signal
    inp_amp = np.sqrt(X0**2 + Y0**2)
    inp_phi = np.arctan2(Y0, X0)
    inp_signal = inp_amp * np.cos(omega * circuit_time_grid + inp_phi)

    # Build the RLC circuit response kernel
    # Transfer function: (1/Q) / (s^2/omega^2 + s/(omega*Q) + 1)
    num = [1.0 / Q]
    den = [1.0 / (omega**2), 1.0 / (omega * Q), 1.0]
    sys = TransferFunction(num, den)

    # Apply the RLC circuit response kernel
    _, out_signal, _ = lsim(sys, inp_signal, circuit_time_grid)

    # Heterodyne out the carrier frequency
    # The filter's 64 Hz is a fixed design rate, not the sampling rate of
    # out_signal, so the filter does not depend on dt
    X = 2.0 * _lowpass(out_signal * np.sin(omega * circuit_time_grid))
    Y = 2.0 * _lowpass(out_signal * np.cos(omega * circuit_time_grid))

    # Downsample the rotating frame waveform
    down_factor = len(X) / (up_factor * X_user.size)
    down_factor = int(np.floor(down_factor))
    dt = dt * down_factor

    # A zero downsampling factor gives empty waveforms, where a zero slice step would raise
    if down_factor == 0:
        X = X[:0]
        Y = Y[:0]
        circuit_time_grid = circuit_time_grid[:0]
    else:
        X = X[::down_factor]
        Y = Y[::down_factor]
        circuit_time_grid = circuit_time_grid[::down_factor]

    # Do time shift compensation
    if model == 'pwl_tsc':
        circuit_time_grid = circuit_time_grid - 2.0 * Q / omega

    # Diagnostic plotting if requested
    if diagnostic_plot:
        plt.plot(circuit_time_grid, X, '-', color=rgb_rd)
        plt.plot(circuit_time_grid, Y, '-', color=rgb_bd)
        kxlabel('time, seconds')
        plt.gca().set_xmargin(0.0)
        kylabel('amplitude, rad/s')
        kgrid()
        klegend(['X, user', 'Y, user', 'X, input', 'Y, input', 'X, output', 'Y, output'], loc='best')

    return X, Y, dt


def _grumble(
    X_user: np.ndarray,
    Y_user: np.ndarray,
    dt_user: int | float | np.integer | np.floating,
    omega: int | float | np.integer | np.floating,
    Q: int | float | np.integer | np.floating,
    model: str,
    up_factor: int | float | np.integer | np.floating,
    diagnostic_plot: bool,
) -> None:
    """Input validation for restrans."""

    if not np.isscalar(dt_user) or not np.isreal(dt_user) or not np.isfinite(dt_user) or dt_user <= 0:
        raise ValueError('dt_user must be a finite positive real scalar.')

    if (
        not isinstance(X_user, np.ndarray)
        or not np.isrealobj(X_user)
        or X_user.ndim != 1
        or not isinstance(Y_user, np.ndarray)
        or not np.isrealobj(Y_user)
        or Y_user.ndim != 1
    ):
        raise ValueError('X_user and Y_user must be real 1D arrays.')

    if X_user.size != Y_user.size:
        raise ValueError('X_user and Y_user must have the same number of elements.')

    if not np.isscalar(omega) or not np.isreal(omega) or not np.isfinite(omega) or omega <= 0:
        raise ValueError('omega must be a finite positive real scalar.')

    if not np.isscalar(Q) or not np.isreal(Q) or not np.isfinite(Q) or Q <= 0:
        raise ValueError('Q must be a finite positive real scalar.')

    if not isinstance(model, str) or model not in ('pwc', 'pwl', 'pwl_tsc'):
        raise ValueError("model must be 'pwc', 'pwl', or 'pwl_tsc'.")

    # The numeric-type test is first, so a list or an array is rejected before any comparison
    if (
        not isinstance(up_factor, (int, float, np.integer, np.floating))
        or not np.isreal(up_factor)
        or not np.isscalar(up_factor)
        or not np.isfinite(up_factor)
        or up_factor < 1
        or up_factor % 1 != 0
    ):
        raise ValueError('up_factor must be a finite positive real integer.')

    if dt_user < (np.pi / omega):
        raise ValueError('dt_user breaks rotating frame approximation.')

    if not isinstance(diagnostic_plot, bool):
        raise ValueError('diagnostic_plot must be True or False.')
