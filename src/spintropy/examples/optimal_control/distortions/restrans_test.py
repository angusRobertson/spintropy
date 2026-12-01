"""
Resonator transform test. Sends a square pulse into a simple
resonator model and plots the time-domain response.

Translated from restrans_test.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    u.rasulov@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

from spintropy import kfigure, ktitle, restrans, scale_figure

import matplotlib.pyplot as plt


def restrans_test():
    """Resonator transform test with RLC response simulation."""

    # Get a pulse shape
    # DIV: 299769ebb87df11209030b
    pulse_in = np.random.randn(51, 2)
    pulse_in[:3, :] = 0
    pulse_in[-3:, :] = 0

    # Get a figure going
    kfigure()
    scale_figure(np.array([2.0, 1.0]))

    # RLC response simulation, 1H @ 14.1 Tesla
    plt.subplot(1, 2, 1)
    restrans(pulse_in[:, 0], pulse_in[:, 1], 1e-6, 2 * np.pi * 600e6, 50, 'pwc', 100, diagnostic_plot=True)
    ktitle(r'$^{1}$H @ 14.1 Tesla')

    # RLC response simulation, 15N @ 14.1 Tesla
    plt.subplot(1, 2, 2)
    restrans(pulse_in[:, 0], pulse_in[:, 1], 1e-6, 2 * np.pi * 60e6, 50, 'pwc', 100, diagnostic_plot=True)
    ktitle(r'$^{15}$N @ 14.1 Tesla')
    plt.show()


if __name__ == '__main__':
    restrans_test()
