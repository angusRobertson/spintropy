"""
Pulse-acquire NMR spectrum in a system with a hypothetical scalar
coupling to a 235U nucleus. The spectral lines should be split
accordingly.

Translated from high_spin_system_1.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import acquire, apodisation, basis, create, kfigure, liquid, plot_1d, spinach_capture, state

import matplotlib.pyplot as plt


def high_spin_system_1():
    """Pulse-acquire NMR spectrum with 235U coupling."""

    # Magnet field
    sys = {}
    sys['magnet'] = 14.1

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Spin system
    sys['isotopes'] = ['1H', '235U', '1H', '1H']
    inter = {}
    inter['zeeman'] = {'scalar': [-0.5, 0.0, 2.5, 1.3]}
    inter['coupling'] = {'scalar': [[None] * 4 for _ in range(4)]}
    inter['coupling']['scalar'][0][1] = 100
    inter['coupling']['scalar'][2][3] = 50
    inter['coupling']['scalar'][3][3] = 0

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Pulse sequence parameters
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['rho0'] = state(spin_system, 'L+', '1H')
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['decouple'] = []
    parameters['offset'] = 0
    parameters['sweep'] = 3500
    parameters['npoints'] = 1024
    parameters['zerofill'] = 4096
    parameters['axis_units'] = 'ppm'
    parameters['invert_axis'] = 1

    # Simulation
    fid = liquid(spin_system, acquire, parameters, 'nmr')

    # Apodization
    fid = apodisation(spin_system, fid, [['exp', 6]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    high_spin_system_1()
