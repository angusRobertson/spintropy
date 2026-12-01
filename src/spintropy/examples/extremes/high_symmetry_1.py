"""
1H NMR spectrum of a large and highly symmetric spin system
with two tert-butyl groups supplied by Eberhard Matern. Done
by brute force time-domain propagation in Hilbert space.

WARNING: needs 32 CPU cores, 128 GB of RAM and
         a Titan V or later.

Run time on the above: hours

Translated from high_symmetry_1.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    eberhard.matern@t-online.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import acquire, apodisation, basis, create, kfigure, liquid, plot_1d, spinach_capture, state

import matplotlib.pyplot as plt


def high_symmetry_1():
    """1H NMR spectrum of a highly symmetric spin system in Hilbert space."""

    # Isotopes
    sys = {}
    # fmt: off
    sys['isotopes'] = ['31P', '31P', '1H', '1H',
                       '1H', '1H', '1H', '1H', '1H', '1H', '1H', '1H', '1H',
                       '1H', '1H', '1H', '1H', '1H', '1H', '1H', '1H', '1H']
    # fmt: on

    # Magnetic induction
    sys['magnet'] = 9.39798

    # Chemical shifts
    inter = {}
    # fmt: off
    inter['zeeman'] = {'scalar': [-43.844, -43.844, 4.090, 4.090,
                                   1.354, 1.354, 1.354, 1.354, 1.354, 1.354, 1.354, 1.354, 1.354,
                                   1.354, 1.354, 1.354, 1.354, 1.354, 1.354, 1.354, 1.354, 1.354]}
    # fmt: on

    # Scalar couplings
    n_spins = 22
    inter['coupling'] = {'scalar': [[None] * n_spins for _ in range(n_spins)]}
    inter['coupling']['scalar'][0][1] = 301.99
    inter['coupling']['scalar'][0][2] = -321.62
    inter['coupling']['scalar'][1][3] = -321.62
    inter['coupling']['scalar'][0][3] = -19.15
    inter['coupling']['scalar'][1][2] = -19.15

    # Couplings from the first 31P to tert-butyl protons 4-12
    for i in range(4, 13):
        inter['coupling']['scalar'][0][i] = 15.63

    # Couplings from the second 31P to tert-butyl protons 13-21
    for i in range(13, 22):
        inter['coupling']['scalar'][1][i] = 15.63

    # Basis set
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Algorithmic options
    # sys['enable'] = ['gpu']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['rho0'] = state(spin_system, 'L+', '1H')
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['decouple'] = []
    parameters['offset'] = 1150
    parameters['sweep'] = 2400
    parameters['npoints'] = 4096
    parameters['zerofill'] = 32768
    parameters['axis_units'] = 'ppm'
    parameters['invert_axis'] = 1

    # Simulation
    fid = liquid(spin_system, acquire, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['exp', 5]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    high_symmetry_1()
