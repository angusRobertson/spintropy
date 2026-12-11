"""
1H NMR spectrum of strychnine including an accurate model of
line widths via Redfield superoperator.

Translated from pa_strychnine.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import acquire, apodisation, basis, create, kfigure, liquid, plot_1d, spinach_capture, state, strychnine

import matplotlib.pyplot as plt


def pa_strychnine():
    """1H NMR spectrum of strychnine with Redfield relaxation."""

    # Read spin system properties
    sys, inter = strychnine(['1H'])

    # Magnet field
    sys['magnet'] = 14.1

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-2'
    bas['connectivity'] = 'scalar_couplings'
    bas['prox_level'] = 1

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'kite'
    inter['tau_c'] = [200e-12]

    # Algorithmic options
    sys['enable'] = ['zte', 'greedy']
    sys['tols'] = {'prox_cutoff': 4.0}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['rho0'] = state(spin_system, 'L+', '1H')
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['decouple'] = []
    parameters['offset'] = 2800
    parameters['sweep'] = 6500
    parameters['npoints'] = 8192
    parameters['zerofill'] = 65536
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
    pa_strychnine()
