"""
Two-spin asymmetric magnetization flux problem.

Translated from flux_asymmetric.m

Calculation time: seconds.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import acquire, apodisation, basis, create, kfigure, liquid, plot_1d, spinach_capture, state

import matplotlib.pyplot as plt


def flux_asymmetric():
    """Two-spin asymmetric magnetization flux problem."""

    # System specification
    sys = {'magnet': 14.1, 'isotopes': ['1H', '1H']}
    inter = {}
    inter['zeeman'] = {'scalar': [0, 3]}
    inter['chem'] = {'flux_rate': np.array([[0.0, 5e2], [2e3, 0.0]]), 'flux_type': 'intermolecular'}

    # Basis specification
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['1H']
    # Initial concentrations are specified here
    parameters['rho0'] = 2e3 * state(spin_system, ['L+'], [0]) + 5e2 * state(spin_system, ['L+'], [1])
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['decouple'] = []
    parameters['offset'] = 900
    parameters['sweep'] = 5000
    parameters['npoints'] = 512
    parameters['zerofill'] = 1024
    parameters['axis_units'] = 'ppm'
    parameters['invert_axis'] = 1

    # Simulation
    fid = liquid(spin_system, acquire, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['exp', 6]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    flux_asymmetric()
