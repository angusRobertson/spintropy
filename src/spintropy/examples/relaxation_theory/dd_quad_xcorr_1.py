"""
Complete Bloch-Redfield-Wangsness relaxation superoperator in a system
with a quadrupolar coupling and a dipole coupling. Spinach relaxation
theory module automatically accounts for all cross-correlations (dipole-
quadrupole cross-correlation is present in this case). Dipolar couplings
are computed from Cartesian coordinates of the two spins.

Translated from dd_quad_xcorr_1.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

import matplotlib.pyplot as plt

from spintropy import acquire, apodisation, basis, create, kfigure, liquid, plot_1d, spinach_capture, state


def dd_quad_xcorr_1():
    """DD-quadrupole cross-correlation relaxation example."""

    # System specification
    sys = {'magnet': 14.1, 'isotopes': ['1H', '14N']}
    inter = {'coupling': {'scalar': [[0, 50], [50, 0]]}}

    # Quadrupolar coupling eigenvalues and Euler angles
    inter['coupling']['eigs'] = [[None, None], [None, None]]
    inter['coupling']['eigs'][1][1] = np.array([1e4, 1e4, -2e4])
    inter['coupling']['euler'] = [[None, None], [None, None]]
    inter['coupling']['euler'][1][1] = np.array([0, 0, 0])

    # Coordinates
    inter['coordinates'] = [np.array([0, 0, 0]), np.array([0, 0, 1.02])]

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'secular'
    inter['tau_c'] = [1e-9]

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
    parameters['rho0'] = state(spin_system, 'L+', '1H')
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['decouple'] = []
    parameters['offset'] = 0
    parameters['sweep'] = 500
    parameters['npoints'] = 128
    parameters['zerofill'] = 512
    parameters['axis_units'] = 'Hz'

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
    dd_quad_xcorr_1()
