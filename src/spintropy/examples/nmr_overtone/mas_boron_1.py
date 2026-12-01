"""
Overtone Z-detection 10B magic angle spinning NMR spectrum.
The sample is spinning in the JEOL direction. Parameters from
Nghia Duong and Yusuke Nishiyama. The simulation focuses on
the most intense of the five overtone spinning sidebands.

Translated from mas_boron_1.m

Calculation time: hours

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

import matplotlib.pyplot as plt

from spintropy import basis, create, eeqq2nqi, kfigure, overtone_a, plot_1d, singlerot, spinach_capture, state


def mas_boron_1():
    """Overtone Z-detection 10B MAS NMR spectrum."""

    # System specification
    sys = {'magnet': 16.4, 'isotopes': ['10B']}
    inter = {'coupling': {'matrix': [[None]]}}
    inter['coupling']['matrix'][0][0] = eeqq2nqi(0.7e6, 0.0, 3, np.array([0, 0, 0]))

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Relaxation theory
    inter['relaxation'] = ['damp']
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'zero'
    inter['damp_rate'] = 50

    # Algorithmic options
    sys['disable'] = ['trajlevel']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {
        'max_rank': 12,
        'axis': [np.sqrt(2 / 3), 0, np.sqrt(1 / 3)],
        'rate': 70000,
        'grid': 'rep_2ang_800pts_sph',
        'sweep': [-141e3, -139e3],
        'npoints': 256,
        'zerofill': 256,
        'rho0': state(spin_system, 'Lz', '10B'),
        'coil': state(spin_system, 'Lz', '10B'),
        'spins': ['10B'],
        'axis_units': 'kHz',
        'verbose': 0,
    }

    # Simulation
    spectrum = singlerot(spin_system, overtone_a, parameters, 'qnmr')

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    mas_boron_1()
