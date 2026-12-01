"""
Overtone 10B magic angle spinning NMR spectrum. The sample is
spinning in the JEOL direction. Parameters from Nghia Duong
and Yusuke Nishiyama, realistic RF power and pulse width.

Translated from mas_boron_2.m

Calculation time: hours

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

import matplotlib.pyplot as plt

from spintropy import (
    basis,
    create,
    eeqq2nqi,
    kfigure,
    operator,
    overtone_pa,
    plot_1d,
    singlerot,
    spinach_capture,
    state,
)


def mas_boron_2():
    """Overtone 10B MAS NMR with realistic RF power."""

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
    inter['damp_rate'] = 100

    # Algorithmic options
    sys['disable'] = ['trajlevel']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Magic angle
    theta = np.arctan(np.sqrt(2))

    # Sequence parameters
    parameters = {
        'max_rank': 12,
        'axis': [np.sqrt(2 / 3), 0, np.sqrt(1 / 3)],
        'rate': 70000,
        'grid': 'rep_2ang_200pts_sph',
        'sweep': [-141e3, -139e3],
        'npoints': 256,
        'zerofill': 256,
        'rho0': state(spin_system, 'Lz', '10B'),
        'coil': (np.cos(theta) * state(spin_system, 'Lz', '10B') + np.sin(theta) * state(spin_system, 'Lx', '10B')),
        'Lx': (np.cos(theta) * operator(spin_system, 'Lz', '10B') + np.sin(theta) * operator(spin_system, 'Lx', '10B')),
        'spins': ['10B'],
        'axis_units': 'kHz',
        'rf_pwr': 2 * np.pi * 50e3 / np.sin(theta),
        'rf_dur': 2e-3,
        'rf_frq': -140e3,
        'method': 'average',
        'verbose': 1,
    }

    # Simulation
    spectrum = singlerot(spin_system, overtone_pa, parameters, 'qnmr')

    # Phasing
    spectrum = np.exp(1j * 1.45) * spectrum

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    mas_boron_2()
