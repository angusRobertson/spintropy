"""
A time-domain pulse-acquire version of the EasySpin biaryl test file,
with acknowledgements to Stefan Stoll.

The Spinach simulation is run using explicit time propagation in Liou-
ville space. Full symmetry treatment using the S2xS2xS2xS2xS2xS2 group
direct product is performed.

Translated from pulse_acquire_biaryl.m

Calculation time: seconds

MATLAB implementation author(s):

    matthew.krzystyniak@oerc.ox.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

import matplotlib.pyplot as plt

from spintropy import acquire, apodisation, basis, create, kfigure, liquid, plot_1d, spinach_capture, state


def pulse_acquire_biaryl():
    """Pulse-acquire FFT ESR of biaryl radical with S2^6 symmetry."""

    # Magnet induction
    sys = {'magnet': 0.33}

    # Isotope list
    sys['isotopes'] = ['E', '14N', '1H', '1H', '1H', '1H', '1H', '14N', '1H', '1H', '1H', '1H', '1H']

    # Basis set
    bas = {
        'formalism': 'sphten-liouv',
        'approximation': 'none',
        'longitudinal': [['1H', '14N']],
        'projections': [+1],
        'sym_group': ['S2', 'S2', 'S2', 'S2', 'S2', 'S2'],
        'sym_spins': [[1, 7], [2, 8], [3, 9], [4, 10], [5, 11], [6, 12]],
    }

    # Zeeman interactions
    inter = {'zeeman': {'scalar': [None] * 13}}
    inter['zeeman']['scalar'][0] = 2.00316

    # Spin-spin couplings
    inter['coupling'] = {'scalar': [[None] * 13 for _ in range(13)]}
    inter['coupling']['scalar'][0][1] = 12.16e6
    inter['coupling']['scalar'][0][2] = -6.7e6
    inter['coupling']['scalar'][0][3] = -1.82e6
    inter['coupling']['scalar'][0][4] = -7.88e6
    inter['coupling']['scalar'][0][5] = -0.64e6
    inter['coupling']['scalar'][0][6] = 67.93e6
    inter['coupling']['scalar'][0][7] = 12.16e6
    inter['coupling']['scalar'][0][8] = -6.7e6
    inter['coupling']['scalar'][0][9] = -1.82e6
    inter['coupling']['scalar'][0][10] = -7.88e6
    inter['coupling']['scalar'][0][11] = -0.64e6
    inter['coupling']['scalar'][0][12] = 67.93e6

    # Relaxation theory
    inter['relaxation'] = ['damp']
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'zero'
    inter['damp_rate'] = 5e5

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment parameters
    parameters = {
        'spins': ['E'],
        'rho0': state(spin_system, 'L+', 'E'),
        'coil': state(spin_system, 'L+', 'E'),
        'decouple': [],
        'offset': 0,
        'sweep': 3e8,
        'npoints': 4096,
        'zerofill': 16384,
        'axis_units': 'GHz-labframe',
        'derivative': 1,
        'invert_axis': 1,
    }

    # Simulation
    fid = liquid(spin_system, acquire, parameters, 'esr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['none']])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plot the spectrum
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    pulse_acquire_biaryl()
