"""
HiPER instrument filter function kernel estimation from
the quadrature components recorded by an antenna placed
close to the sample location.

Translated from kernel_from_antenna.m

MATLAB implementation author(s):

    Rob Hunter
    Hassane el-Mkami
    Graham Smith
    Yujie Zhao
    Shebha Anandhi Jegadeesan
    Guinevere Mathies
    Ilya Kuprov

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.io import loadmat, savemat

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from spintropy import fft_freq_axis, kernelest, kfigure, kgrid, ktitle, kxlabel, kylabel, scale_figure, spinach_capture
from spintropy.demodata import demodata_path


def kernel_from_antenna():
    """HiPER filter function kernel estimated from an antenna readout."""

    # Read the experimental data
    # DIV: f3824a9eb0ee54f11b26fb
    antenna_data = loadmat(demodata_path('mat', 'kernel_estimation', 'xix_on_resonance.mat'))
    time_ns = antenna_data['time_ns'].ravel()
    real_part = antenna_data['real_part'].ravel()
    imag_part = antenna_data['imag_part'].ravel()

    # Plot the experimental data
    kfigure()
    scale_figure(np.array([1.0, 1.5]))
    ax = plt.subplot(3, 1, 1)
    ax.plot(time_ns, np.column_stack([real_part, imag_part]))
    ax.set_xlim([60, 500])
    _ylim_padded(ax)
    kgrid(ax=ax)
    kxlabel('time, ns', ax=ax)
    kylabel('mV', ax=ax)
    ktitle('instrument readout', ax=ax)

    # Make ideal XiX waveform with ten 36 ns periods
    xix_block = np.concatenate([np.ones(36), -np.ones(36)])

    # Time shift
    ts = 2

    # Ten blocks between a leading and a trailing run of zeros
    # DIV: f40f69c0fe3f0a714f18e7
    real_ideal = np.concatenate([np.zeros(175 - ts)] + [xix_block] * 10 + [np.zeros(257 + ts)])
    imag_ideal = np.zeros(1152)

    # Plot the ideal waveform
    ax = plt.subplot(3, 1, 2)
    ax.plot(time_ns, np.column_stack([real_ideal, imag_ideal]))
    ax.set_xlim([60, 500])
    _ylim_padded(ax)
    kgrid(ax=ax)
    kxlabel('time, ns', ax=ax)
    kylabel('a.u.', ax=ax)
    ktitle('ideal waveform', ax=ax)

    # Extract the kernel
    x = real_ideal + 1j * imag_ideal
    y = real_part + 1j * imag_part
    h = kernelest(x, y, 32, 'tikh', 'causal', 10)

    # Save the kernel into the working directory
    # DIV: 9ea4bb6d2aa9fc4696e892
    savemat('hiper_kernel_antenna.mat', {'h': np.reshape(h, (-1, 1))})

    # Compute and plot the convolution
    y = np.convolve(x, h)
    y = y[: x.size]
    ax = plt.subplot(3, 1, 3)
    ax.plot(time_ns, np.column_stack([np.real(y), np.imag(y)]))
    ax.set_xlim([60, 500])
    _ylim_padded(ax)
    kgrid(ax=ax)
    kxlabel('time, ns', ax=ax)
    kylabel('mV', ax=ax)
    ktitle('ideal $+$ filter function', ax=ax)

    # Plot the kernel
    kfigure()
    scale_figure(np.array([0.75, 1.5]))
    time_axis = 0.5 * np.arange(32)
    ax = plt.subplot(2, 1, 1)
    ax.plot(time_axis, np.column_stack([np.real(h), np.imag(h)]))
    _xlim_tight(ax)
    _ylim_padded(ax)
    kgrid(ax=ax)
    ktitle('filter function kernel', ax=ax)
    kxlabel('time, ns', ax=ax)
    kylabel('mV', ax=ax)

    # Plot the frequency response
    # DIV: cdf8f1fdafe832820d5988
    h = np.abs(np.fft.fftshift(np.fft.fft(h, 128)))
    freq_axis, _, _ = fft_freq_axis(32, 0.5, 128 - 32)
    ax = plt.subplot(2, 1, 2)
    ax.plot(freq_axis, h)
    _xlim_tight(ax)
    _ylim_padded(ax)
    kgrid(ax=ax)
    ktitle('frequency response', ax=ax)
    kxlabel('frequency, GHz', ax=ax)
    kylabel('abs. value, a.u.', ax=ax)

    # Display the figures
    plt.show()

    # Record the outputs for parity comparison
    spinach_capture(real_ideal=real_ideal, imag_ideal=imag_ideal, y=y, time_axis=time_axis, h=h, freq_axis=freq_axis)


def _xlim_tight(ax: Axes) -> None:
    """Fits the horizontal limits of one set of axes tightly to the data range."""

    # Fit the horizontal limits exactly to the data range
    ax.autoscale(enable=True, axis='x', tight=True)


def _ylim_padded(ax: Axes) -> None:
    """Pads the vertical limits of one set of axes around the data range."""

    # Fit the vertical limits to the data range plus a margin of 7% of that range on each side
    # DIV: 20034dfc2b9b603091f3a5
    ax.set_ymargin(0.07)
    ax.autoscale(enable=True, axis='y', tight=False)


if __name__ == '__main__':
    kernel_from_antenna()
