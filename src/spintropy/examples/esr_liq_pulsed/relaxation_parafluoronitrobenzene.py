"""
A pulse-acquire FFT version of the EasySpin parafluoronitrobenzene test
file, with acknowledgements to Stefan Stoll.

The Spinach simulation is run using explicit time propagation in Liouville
space, including secular Redfield relaxation superoperator.

Translated from relaxation_parafluoronitrobenzene.m

Calculation time: minutes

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


def relaxation_parafluoronitrobenzene():
    """ESR of parafluoronitrobenzene with Redfield relaxation."""

    # Magnet field
    sys = {'magnet': 0.33898}

    # Isotope list
    sys['isotopes'] = ['E', '14N', '19F', '1H', '1H', '1H', '1H']

    # Basis set
    bas = {
        'formalism': 'sphten-liouv',
        'approximation': 'none',
        'zero_quantum': [['1H']],
        'sym_group': ['S2', 'S2'],
        'sym_spins': [[3, 4], [5, 6]],
    }

    # Zeeman interactions
    inter = {'zeeman': {'eigs': [None] * 7, 'euler': [None] * 7}}
    inter['zeeman']['eigs'][0] = [2.0032, 2.0012, 2.0097]
    inter['zeeman']['euler'][0] = [0, 0, 0]

    # Spin-spin couplings
    inter['coupling'] = {'eigs': [[None] * 7 for _ in range(7)], 'euler': [[None] * 7 for _ in range(7)]}
    inter['coupling']['eigs'][0][1] = (40.40 + np.array([24, -12, -12])) * 1e6
    inter['coupling']['eigs'][0][2] = (22.51 + np.array([34.9, -19.8, -15])) * 1e6
    inter['coupling']['eigs'][0][3] = np.array([9.69, 9.69, 9.69]) * 1e6
    inter['coupling']['eigs'][0][4] = np.array([9.69, 9.69, 9.69]) * 1e6
    inter['coupling']['eigs'][0][5] = np.array([3.16, 3.16, 3.16]) * 1e6
    inter['coupling']['eigs'][0][6] = np.array([3.16, 3.16, 3.16]) * 1e6
    inter['coupling']['euler'][0][1] = [0, 0, 0]
    inter['coupling']['euler'][0][2] = [0, 0, 0]
    inter['coupling']['euler'][0][3] = [0, 0, 0]
    inter['coupling']['euler'][0][4] = [0, 0, 0]
    inter['coupling']['euler'][0][5] = [0, 0, 0]
    inter['coupling']['euler'][0][6] = [0, 0, 0]

    # Relaxation superoperator
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'secular'
    inter['tau_c'] = [160e-12]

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
        'offset': -1e7,
        'sweep': 2e8,
        'npoints': 1024,
        'zerofill': 4096,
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
    relaxation_parafluoronitrobenzene()
