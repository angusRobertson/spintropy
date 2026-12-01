"""
HiPER instrument filter function kernel application to
a complicated shaped pulse and a comparison with expe-
rimental measurement at the instrument.

Translated from kernel_application.m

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
from scipy.io import loadmat

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from spintropy import kfigure, kgrid, ktitle, kxlabel, kylabel, scale_figure, spinach_capture
from spintropy.demodata import demodata_path


def kernel_application():
    """HiPER instrument filter function kernel applied to a shaped pulse."""

    # Read the input pulse
    # DIV: 260e84c64eb702a72e57fd
    input_pulse = loadmat(demodata_path('mat', 'kernel_estimation', 'shaped_pulse_inp.mat'))
    time_ns = input_pulse['time_ns'].ravel()
    real_part = input_pulse['real_part'].ravel()
    imag_part = input_pulse['imag_part'].ravel()

    # Plot the input pulse
    kfigure()
    scale_figure(np.array([1.0, 1.5]))
    ax = plt.subplot(3, 1, 1)
    ax.plot(time_ns, np.column_stack([real_part, imag_part]))
    _axis_limits(ax)
    kgrid(ax=ax)
    kxlabel('time, ns', ax=ax)
    kylabel('a.u.', ax=ax)
    ktitle('input pulse', ax=ax)

    # Load appropriate HiPER kernel
    kernel = loadmat(demodata_path('mat', 'kernel_estimation', 'hiper_kernel_antenna.mat'))
    h = kernel['h'].ravel()

    # Compute and plot the convolution
    x = real_part + 1j * imag_part
    y = np.convolve(x, h)
    y = y[: x.size]
    ax = plt.subplot(3, 1, 2)
    ax.plot(time_ns, np.column_stack([np.real(y), np.imag(y)]))
    _axis_limits(ax)
    kgrid(ax=ax)
    kxlabel('time, ns', ax=ax)
    kylabel('a.u.', ax=ax)
    ktitle('ideal $+$ filter function', ax=ax)

    # Read the measured pulse
    # DIV: 67eea4fb973040b9e0bc21
    output_pulse = loadmat(demodata_path('mat', 'kernel_estimation', 'shaped_pulse_out.mat'))
    time_ns = output_pulse['time_ns'].ravel()
    real_part = output_pulse['real_part'].ravel()
    imag_part = output_pulse['imag_part'].ravel()
    real_part = real_part[173:934]
    imag_part = imag_part[173:934]
    time_ns = time_ns[173:934]
    time_ns = time_ns - time_ns[0]

    # Plot the measured pulse
    ax = plt.subplot(3, 1, 3)
    ax.plot(time_ns, np.column_stack([real_part, imag_part]))
    _axis_limits(ax)
    kgrid(ax=ax)
    kxlabel('time, ns', ax=ax)
    kylabel('a.u.', ax=ax)
    ktitle('measured pulse', ax=ax)

    # Display the figure
    plt.show()

    # Record the outputs for parity comparison
    spinach_capture(time_ns=time_ns, real_part=real_part, imag_part=imag_part, y=y)


def _axis_limits(ax: Axes) -> None:
    """Fits the horizontal limits of one set of axes tightly to the data range and pads the vertical ones."""

    # Fit the horizontal limits exactly to the data range
    ax.set_xmargin(0.0)

    # Pad the vertical limits by 7% of the data range on each side
    # DIV: 366947e1066200f9d26fda
    ax.set_ymargin(0.07)


if __name__ == '__main__':
    kernel_application()
