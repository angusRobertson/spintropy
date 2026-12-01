"""
Overtone 10B magic angle spinning NMR spectrum. The sample is
spinning in the JEOL direction. Parameters from Nghia Duong
and Yusuke Nishiyama. An unphysically strong pulse is used
to obtain a panoramic spectrum.

Translated from mas_boron_3.m

Calculation time: hours

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

import matplotlib.pyplot as plt

from spintropy import basis, create, eeqq2nqi, kfigure, overtone_a, plot_1d, singlerot, spinach_capture, state


def mas_boron_3():
    """Panoramic overtone 10B MAS NMR spectrum."""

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
    inter['damp_rate'] = 1000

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
        'grid': 'rep_2ang_200pts_oct',
        'sweep': [-200e3, 200e3],
        'npoints': 4096,
        'zerofill': 4096,
        'rho0': state(spin_system, 'Lz', '10B'),
        'coil': state(spin_system, 'Lz', '10B'),
        'spins': ['10B'],
        'axis_units': 'kHz',
        'verbose': 1,
    }

    # Simulation
    spectrum = singlerot(spin_system, overtone_a, parameters, 'qnmr')

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    mas_boron_3()
