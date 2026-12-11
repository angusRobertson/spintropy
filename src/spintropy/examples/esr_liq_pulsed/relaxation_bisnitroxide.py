"""
X-band pulse-acquire FFT ESR spectrum of a bisnitroxide radical,
using explicit time domain simulation with Redfield relaxation
superoperator. Parameters from https://doi.org/10.1039/C8CP06819D

Translated from relaxation_bisnitroxide.m

Calculation time: seconds

MATLAB implementation author(s):

    fmentink@magnet.fsu.edu

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

import matplotlib.pyplot as plt

from spintropy import (
    acquire,
    add_citation,
    apodisation,
    basis,
    create,
    kfigure,
    liquid,
    plot_1d,
    spinach_capture,
    state,
)


@add_citation('MentinkVigier2019', 'Bisnitroxide spin Hamiltonian parameters')
def relaxation_bisnitroxide():
    """ESR spectrum of bisnitroxide with Redfield relaxation."""

    # Spin system
    sys = {'isotopes': ['E', 'E', '14N', '14N']}

    # Zeeman interactions
    inter = {'zeeman': {'eigs': [None] * 4, 'euler': [None] * 4}}
    inter['zeeman']['eigs'][0] = [2.00925, 2.00605, 2.00205]
    inter['zeeman']['euler'][0] = [0, 0, 0]
    inter['zeeman']['eigs'][1] = [2.00925, 2.00605, 2.00205]
    inter['zeeman']['euler'][1] = np.array([123.1, 129.8, -46.6]) * np.pi / 180
    inter['zeeman']['eigs'][2] = [0, 0, 0]
    inter['zeeman']['euler'][2] = [0, 0, 0]
    inter['zeeman']['eigs'][3] = [0, 0, 0]
    inter['zeeman']['euler'][3] = [0, 0, 0]

    # Couplings
    inter['coupling'] = {
        'eigs': [[None] * 4 for _ in range(4)],
        'euler': [[None] * 4 for _ in range(4)],
        'scalar': [[None] * 4 for _ in range(4)],
    }
    inter['coupling']['eigs'][0][1] = np.array([17.5, 17.5, -35]) * 1e6
    inter['coupling']['eigs'][0][2] = np.array([18, 17, 103]) * 1e6
    inter['coupling']['eigs'][1][3] = np.array([18, 17, 103]) * 1e6
    inter['coupling']['euler'][0][1] = np.array([-174, 74, 0]) * np.pi / 180
    inter['coupling']['euler'][0][2] = np.array([0, 0, 0]) * np.pi / 180
    inter['coupling']['euler'][1][3] = np.array([123.1, 129.8, -46.6]) * np.pi / 180
    inter['coupling']['scalar'][0][1] = -2 * 16e6

    # Magnet induction
    sys['magnet'] = 0.35

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Relaxation theory
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'labframe'
    inter['tau_c'] = [4e-10]

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {
        'spins': ['E'],
        'rho0': state(spin_system, 'L+', 'E'),
        'coil': state(spin_system, 'L+', 'E'),
        'decouple': [],
        'offset': 0,
        'sweep': 5e8,
        'npoints': 512,
        'zerofill': 1024,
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

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    relaxation_bisnitroxide()
