"""
Transmitter and probe distortion kernel of a 400 MHz Bruker
spectrometer fitted with a 4 mm Phoenix MAS probe, estimated
from an oscilloscope recording of an eight-block XiX wave-
form on the 87Rb channel.

The wall clock record is heterodyned into the rotating frame,
the carrier frequency is refined from the residual phase drift
accumulated within each XiX half-block, the remaining constant
phase is removed, and the FIR kernel is then obtained by line-
ar least squares from the ideal and the measured waveforms.

The heterodyne is an analytic signal demodulation, which is
zero-phase: the rotating frame signal is not delayed with re-
spect to the oscilloscope record.

Translated from kernel_from_87rb.m

Calculation time: seconds

MATLAB implementation author(s):

    Maxi Keitel
    Ilya Kuprov

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.io import loadmat, savemat
from scipy.signal import resample_poly

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from spintropy import (
    fft_freq_axis,
    heterodyne,
    kernelest,
    kfigure,
    kgrid,
    klegend,
    ktitle,
    kxlabel,
    kylabel,
    scale_figure,
    spinach_capture,
)
from spintropy.demodata import demodata_path


def kernel_from_87rb():
    """Bruker transmitter and probe distortion kernel from an 87Rb XiX record."""

    # Kernel sampling parameters
    dt_kernel = 1e-7
    n_taps = 40
    t_kernel = dt_kernel * n_taps

    # XiX waveform parameters
    n_blocks = 8
    t_block = 10e-6

    # Start of the XiX waveform in the oscilloscope record
    t_start = 1.11e-5

    # Nominal carrier frequency of the 87Rb channel
    carrier_freq = 131.1468520e6

    # Fractional window inside each half-block, clear of the transitions
    win_start = 0.32
    win_end = 0.48

    # Read the oscilloscope record
    # DIV: c852d4c93934bf9cf6c615
    scope_record = loadmat(demodata_path('mat', 'kernel_estimation', '87Rb_160W_XiX_10us_8repeats.mat'))
    scope_trace = scope_record['scope_trace'].ravel()
    time_scope = scope_record['time_scope'].ravel()
    dt = time_scope[1] - time_scope[0]

    # Plot the raw scope readout
    kfigure()
    scale_figure(np.array([2.0, 1.5]))
    ax = plt.subplot(2, 2, 1)
    ax.plot(time_scope * 1e6, scope_trace)
    _axis_limits(ax)
    kgrid(ax=ax)
    kxlabel(r'time, $\mu$s', ax=ax)
    kylabel('scope reading, a.u.', ax=ax)
    ktitle('wall clock', ax=ax)

    # Segment holding the waveform and its ringdown
    n_start = int(_round_half_away(t_start / dt))
    n_end = n_start + int(_round_half_away((n_blocks * t_block + t_kernel) / dt))

    # Time axis of the segment, relative to the start of the waveform
    time_grid = dt * np.arange(n_end - n_start + 1)

    # Fitting windows inside each XiX half-block
    n_low = _round_half_away((win_start + 0.5 * np.arange(2 * n_blocks)) * t_block / dt).astype(int) + 1
    n_up = _round_half_away((win_end + 0.5 * np.arange(2 * n_blocks)) * t_block / dt).astype(int) + 1

    # Heterodyne the record at the nominal carrier frequency
    real_bruk, imag_bruk = heterodyne(dt, scope_trace, carrier_freq)
    # DIV: b696806e974e723b115ef8
    cplx_bruk = real_bruk[n_start - 1 : n_end] + 1j * imag_bruk[n_start - 1 : n_end]

    # Residual carrier offset from the phase slope in each half-block
    freq_drift = np.zeros(2 * n_blocks)
    for n in range(2 * n_blocks):
        # DIV: fa6a6ccb510750290b9120
        fit_win = slice(n_low[n] - 1, n_up[n])
        phase_fit = np.polyfit(time_grid[fit_win], np.unwrap(np.angle(cplx_bruk[fit_win])), 1)
        freq_drift[n] = phase_fit[0]

    # Refine the carrier frequency, skipping the leading transient block
    carrier_freq = carrier_freq - np.mean(freq_drift[1:]) / (2 * np.pi)

    # Heterodyne the record again at the refined carrier frequency
    real_bruk, imag_bruk = heterodyne(dt, scope_trace, carrier_freq)
    cplx_bruk = real_bruk[n_start - 1 : n_end] + 1j * imag_bruk[n_start - 1 : n_end]

    # Constant phase of the nominally positive XiX half-blocks
    block_phase = np.zeros(n_blocks)
    for n in range(n_blocks):
        fit_win = slice(n_low[2 * n] - 1, n_up[2 * n])
        block_phase[n] = np.angle(np.mean(cplx_bruk[fit_win]))

    # Remove the constant phase and normalise the amplitude
    cplx_bruk = np.exp(-1j * np.angle(np.mean(np.exp(1j * block_phase)))) * cplx_bruk
    cplx_bruk = cplx_bruk / np.max(np.abs(cplx_bruk))

    # Resample onto the kernel time grid
    # DIV: 777b5dc7580f476e0b027c
    real_bruk = resample_poly(np.real(cplx_bruk), int(_round_half_away(1 / dt_kernel)), int(_round_half_away(1 / dt)))
    imag_bruk = resample_poly(np.imag(cplx_bruk), int(_round_half_away(1 / dt_kernel)), int(_round_half_away(1 / dt)))
    cplx_bruk = real_bruk + 1j * imag_bruk
    time_grid = dt_kernel * np.arange(cplx_bruk.size)

    # Ideal XiX waveform, silent after the last block
    xix_ideal = (-1.0) ** np.floor(time_grid / (0.5 * t_block))
    xix_ideal[time_grid >= n_blocks * t_block] = 0

    # Plot the heterodyned signal and the ideal waveform
    ax = plt.subplot(2, 2, 2)
    ax.plot(time_grid * 1e6, xix_ideal)
    ax.plot(time_grid * 1e6, np.column_stack([np.real(cplx_bruk), np.imag(cplx_bruk)]))
    _axis_limits(ax)
    kgrid(ax=ax)
    kxlabel(r'time, $\mu$s', ax=ax)
    kylabel('amplitude, a.u.', ax=ax)
    klegend(['ideal', 'in-phase', 'quadrature'], ax=ax, loc='best')
    ktitle('heterodyned signal', ax=ax)

    # Extract the kernel and normalise the DC component
    h = kernelest(xix_ideal, cplx_bruk, n_taps, 'pinv')
    h = h / np.sum(h)

    # Plot the kernel
    ax = plt.subplot(2, 2, 3)
    ax.plot(dt_kernel * np.arange(n_taps) * 1e6, np.column_stack([np.real(h), np.imag(h)]))
    _axis_limits(ax)
    kgrid(ax=ax)
    kxlabel(r'time, $\mu$s', ax=ax)
    kylabel('amplitude, a.u.', ax=ax)
    klegend(['in-phase', 'quadrature'], ax=ax, loc='best')
    ktitle('impulse response kernel', ax=ax)

    # Plot the frequency response of the kernel
    n_zf = 256 - n_taps
    # DIV: a33036533cbb5982790e53
    freq_axis, _, _ = fft_freq_axis(n_taps, dt_kernel, n_zf)
    ax = plt.subplot(2, 2, 4)
    ax.plot(freq_axis * 1e-6, np.abs(np.fft.fftshift(np.fft.fft(h, n_taps + n_zf))))
    _axis_limits(ax)
    kgrid(ax=ax)
    kxlabel('frequency, MHz', ax=ax)
    kylabel('abs. value, a.u.', ax=ax)
    ktitle('frequency response', ax=ax)

    # Save the kernel
    # DIV: 6c017eba9838b5372f8b95
    savemat('kernel_87rb.mat', {'h': np.reshape(h, (-1, 1)), 'dt_kernel': dt_kernel})

    # Display the figure
    plt.show()

    # Record the outputs for parity comparison
    spinach_capture(
        time_grid=time_grid,
        xix_ideal=xix_ideal,
        cplx_bruk=cplx_bruk,
        dt_kernel=dt_kernel,
        n_taps=n_taps,
        h=h,
        freq_axis=freq_axis,
        n_zf=n_zf,
    )


def _round_half_away(value: np.ndarray | int | float) -> np.ndarray:
    """Rounds half away from zero, the way MATLAB's round() does."""

    # Split off the sign, lift the exact ties to the next integer, put the sign back
    # DIV: 6505a5ec51434b57e8136d
    magnitude = np.abs(value)
    on_a_tie = (magnitude - np.floor(magnitude)) == 0.5

    return np.copysign(np.where(on_a_tie, np.floor(magnitude) + 1.0, np.round(magnitude)), value)


def _axis_limits(ax: Axes) -> None:
    """Pads the horizontal and vertical limits of one set of axes around the data range."""

    # Fit the horizontal limits to the data range plus a margin of 7% of that range on each side
    # DIV: 8d5e8f2f4645c61781e17e
    ax.set_xmargin(0.07)

    # Fit the vertical limits to the data range plus a margin of 7% of that range on each side
    ax.set_ymargin(0.07)


if __name__ == '__main__':
    kernel_from_87rb()
