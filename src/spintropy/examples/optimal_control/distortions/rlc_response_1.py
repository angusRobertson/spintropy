"""
An illustration of the effect of the resonator response function
on a typical composite pulse in NMR spectroscopy. The argument
may be set to 'previous' (default, corresponds to piecewise con-
stant input waveform) or any of the options ('linear', 'cubic',
etc.) supported by MATLAB's interp1() function.

Translated from rlc_response_1.m

Calculation time: seconds.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    u.rasulov@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from scipy.interpolate import Akima1DInterpolator, CubicSpline, PchipInterpolator, interp1d
from scipy.signal import lsim, TransferFunction
import matplotlib.pyplot as plt

from spintropy import kfigure, kgrid, klegend, ktitle, mlinspace, scale_figure, spin
from spintropy.matlab.interp1_nearest import interp1_nearest


def rlc_response_1(interp_type='previous'):
    """RLC bandpass response on a composite pulse waveform."""

    # Settings (14N NMR @ 14.09 Tesla)
    _, gamma_N, _ = spin('14N')
    omega = 14.09 * gamma_N
    Q = 80
    n_slices = 20
    tmax = 50e-6

    # Decide the time grid (4 x Nyquist)
    dt = np.pi / (4 * omega)
    npts = int(np.floor(tmax / dt + 1))
    # KEEP: fd01c20d05fad73d734c3f
    time_grid = mlinspace(0, tmax, npts)

    # Random amplitude component
    amp_part = np.random.rand(n_slices + 1)
    amp_part[0:2] = 0
    amp_part[-3:] = 0
    # KEEP: fd01c20d05fad73d734c3f
    knot_times = mlinspace(0, tmax, n_slices + 1)
    amp_part = _interp1(knot_times, amp_part, time_grid, interp_type)

    # Random phase component
    phi_part = 2 * np.pi * np.random.rand(n_slices + 1)
    phi_part[0:2] = 0
    phi_part[-3:] = 0
    phi_part = _interp1(knot_times, phi_part, time_grid, interp_type)

    # Put the pulse together
    inp_signal = amp_part * np.cos(omega * time_grid + phi_part)

    # Heterodyne out the carrier frequency
    inp_real = amp_part * np.cos(phi_part)
    inp_imag = amp_part * np.sin(phi_part)

    # Plot input signal components
    kfigure()
    scale_figure(np.array([1.75, 1.2]))
    ax_inp_wall = plt.subplot(2, 2, 1)
    ax_inp_wall.plot(1e6 * time_grid, inp_signal)
    ax_inp_wall.set_xlabel(r'time, $\mu$s')
    ax_inp_wall.set_ylabel('voltage, a.u.')
    ktitle(r'input, wall clock', ax=ax_inp_wall)
    kgrid(ax=ax_inp_wall)
    ax_inp_wall.set_xlim([time_grid[0] * 1e6, time_grid[-1] * 1e6])
    ax_inp_wall.set_ylim([-1.1, 1.1])
    ax_inp_het = plt.subplot(2, 2, 2)
    ax_inp_het.plot(1e6 * time_grid, inp_real, label='real')
    ax_inp_het.plot(1e6 * time_grid, inp_imag, label='imag')
    ax_inp_het.set_xlabel(r'time, $\mu$s')
    ax_inp_het.set_ylabel('voltage, a.u.')
    ktitle(r'input, heterodyne at $\omega_{0}$', ax=ax_inp_het)
    kgrid(ax=ax_inp_het)
    ax_inp_het.set_xlim([time_grid[0] * 1e6, time_grid[-1] * 1e6])
    ax_inp_het.set_ylim([-1.1, 1.1])
    klegend(ax=ax_inp_het, loc='best')

    # Build the RLC bandpass response kernel
    num = [1 / (omega * Q), 0]
    den = [1 / (omega**2), 1 / (omega * Q), 1]
    sys_tf = TransferFunction(num, den)

    # Apply the RLC bandpass response kernel
    # DIV: 0f016c029e1a3f6f354375
    time_grid, out_signal, _ = lsim(sys_tf, inp_signal, time_grid)

    # Heterodyne out the carrier frequency
    out_real = +2 * _lowpass(out_signal * np.cos(omega * time_grid))
    out_imag = -2 * _lowpass(out_signal * np.sin(omega * time_grid))

    # Plot output signal components
    ax_out_wall = plt.subplot(2, 2, 3)
    ax_out_wall.plot(1e6 * time_grid, out_signal)
    ax_out_wall.set_xlabel(r'time, $\mu$s')
    ax_out_wall.set_ylabel('voltage, a.u.')
    ktitle('output, wall clock', ax=ax_out_wall)
    kgrid(ax=ax_out_wall)
    ax_out_wall.set_xlim([time_grid[0] * 1e6, time_grid[-1] * 1e6])
    ax_out_wall.set_ylim([-1.1, 1.1])
    ax_out_het = plt.subplot(2, 2, 4)
    ax_out_het.plot(1e6 * time_grid, out_real, label='real')
    ax_out_het.plot(1e6 * time_grid, out_imag, label='imag')
    ax_out_het.set_xlabel(r'time, $\mu$s')
    ax_out_het.set_ylabel('voltage, a.u.')
    ktitle(r'output, heterodyne at $\omega_{0}$', ax=ax_out_het)
    kgrid(ax=ax_out_het)
    ax_out_het.set_xlim([time_grid[0] * 1e6, time_grid[-1] * 1e6])
    ax_out_het.set_ylim([-1.1, 1.1])
    klegend(ax=ax_out_het, loc='best')

    plt.show()


def _lowpass(signal):
    """MATLAB's lowpass(signal,0.1) on a column of the length this example has."""

    # The first half of the symmetric FIR filter that lowpass designs, order 52
    # fmt: off
    half_taps = np.array([
         0.00024488665932047537,  0.0003277800305076091,  0.0002065827546071949,
        -0.0002410623602372165,  -0.0010154389720895835, -0.0019163720739838984,
        -0.002536128707378652,   -0.002360652149126123,  -0.0009755042745269819,
         0.0016804523282904016,   0.005114847192881539,   0.008248001402404124,
         0.009623046191317566,    0.007857816818816886,   0.002235446547879059,
        -0.006754416233357251,   -0.017142549954522097,  -0.025646759408146327,
        -0.028327590287700523,   -0.02161896335101723,   -0.0034685901946565527,
         0.025758032125969207,    0.06292901877201285,    0.10253324178053544,
         0.13777038801245617,     0.16208985514210456,    0.1707692644152786,
    ])
    # fmt: on
    taps = np.concatenate((half_taps, half_taps[-2::-1]))

    # Zeros beyond both ends of the signal, with the filter's delay taken out
    delay = half_taps.size - 1
    return np.convolve(signal, taps)[delay : delay + signal.size]


def _interp1(knot_times, knot_values, query_times, interp_type):
    """MATLAB's interp1 for one of its method names, on uniformly spaced knots."""

    # Methods whose scipy name means what MATLAB's name means
    if interp_type in ('previous', 'next', 'linear'):
        interpolant = interp1d(knot_times, knot_values, kind=interp_type, fill_value='extrapolate')

    # The nearer knot, and the upper one when the two are as near
    elif interp_type == 'nearest':
        return interp1_nearest(knot_times, knot_values, query_times)

    # Methods with a scipy class of their own
    elif interp_type == 'spline':
        interpolant = CubicSpline(knot_times, knot_values, bc_type='not-a-knot')
    elif interp_type == 'pchip':
        interpolant = PchipInterpolator(knot_times, knot_values)
    elif interp_type == 'makima':
        interpolant = Akima1DInterpolator(knot_times, knot_values, method='makima')

    # Cubic convolution has no scipy counterpart
    elif interp_type in ('cubic', 'v5cubic'):
        interpolant = _cubic_convolution(knot_times, knot_values)

    # Complain and bomb out
    else:
        raise ValueError(
            'invalid interpolation method, must be one of: previous, next, nearest, linear, cubic, v5cubic, '
            'pchip, spline, makima.'
        )

    return interpolant(query_times)


def _cubic_convolution(knot_times, knot_values):
    """Keys' cubic convolution interpolant on uniformly spaced knots."""

    # Extend the data by one knot at either end, with Keys' boundary condition
    knot_values = np.asarray(knot_values)
    head = 3 * knot_values[0] - 3 * knot_values[1] + knot_values[2]
    tail = 3 * knot_values[-1] - 3 * knot_values[-2] + knot_values[-3]
    extended = np.concatenate(([head], knot_values, [tail]))

    def interpolant(query_times):
        # Find the knot interval and the fractional position in it
        position = (query_times - knot_times[0]) / (knot_times[1] - knot_times[0])
        idx = np.clip(np.floor(position).astype(int), 0, len(knot_values) - 2)
        frac = position - idx

        # Evaluate the convolution polynomial
        before, start, end, after = extended[idx], extended[idx + 1], extended[idx + 2], extended[idx + 3]
        return start + 0.5 * frac * (
            (end - before)
            + frac * ((2 * before - 5 * start + 4 * end - after) + frac * (3 * start - before - 3 * end + after))
        )

    return interpolant


if __name__ == '__main__':
    rlc_response_1()
