"""
1H NMR spectrum of sucrose (magnetic parameters read in from a DFT
calculation), including Redfield relaxation superoperator.

Translated from pa_sucrose.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, create, g2spinach, gparse, liquid, plot_1d, spinach_capture, state
from spintropy.demodata import demodata_path
from spintropy import acquire, kfigure

import matplotlib.pyplot as plt


def pa_sucrose():
    """1H NMR spectrum of sucrose with Redfield relaxation."""

    # Read the spin system properties (vacuum DFT calculation)
    options = {'min_j': 1.0}
    sys, inter = g2spinach(
        gparse(demodata_path('gaussian', 'standard_systems', 'sucrose.log')), [['H', '1H']], 31.8, options
    )

    # Magnet field
    sys['magnet'] = 14.1

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-2'
    bas['connectivity'] = 'scalar_couplings'
    bas['prox_level'] = 2

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'secular'
    inter['tau_c'] = [1e-9]

    # Proximity cut-off
    sys['tols'] = {'prox_cutoff': 4.0}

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
    parameters['offset'] = 1800
    parameters['sweep'] = 5000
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
    pa_sucrose()
