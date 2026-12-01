"""
Overtone detection 14N magic angle spinning NMR spectrum of
N-acetylvaline, computed using Fokker-Planck formalism. Va-
line quadrupolar tensor data comes from our paper:

           http://dx.doi.org/10.1039/c4cp03994g

Translated from mas_valine_1.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    m.carravetta@soton.ac.uk
    m.concistre@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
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


@add_citation('Haies2015a', '14N overtone NMR quadrupolar parameters')
def mas_valine_1():
    """Overtone 14N MAS NMR spectrum of N-acetylvaline."""

    # System specification
    sys = {'magnet': 14.102, 'isotopes': ['14N']}
    inter = {'coupling': {'matrix': [[None]]}}
    inter['coupling']['matrix'][0][0] = eeqq2nqi(3.21e6, 0.27, 1, np.array([0, 0, 0]))
    inter['zeeman'] = {'eigs': [[57.5, 81.0, 227.0]], 'euler': [np.array([-90, -90, -17]) * (np.pi / 180)]}

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Relaxation theory
    inter['relaxation'] = ['damp']
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'zero'
    inter['damp_rate'] = 2000

    # Algorithmic options
    sys['disable'] = ['krylov', 'trajlevel']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Magic angle
    theta = np.arctan(np.sqrt(2))

    # Spectrum setup
    parameters = {
        'max_rank': 8,
        'axis': [np.sqrt(2 / 3), 0, np.sqrt(1 / 3)],
        'rate': -19840,
        'grid': 'rep_2ang_6400pts_sph',
        'sweep': [75e3, 100e3],
        'npoints': 256,
        'zerofill': 256,
        'rho0': state(spin_system, 'Lz', '14N'),
        'coil': (np.cos(theta) * state(spin_system, 'Lz', '14N') + np.sin(theta) * state(spin_system, 'Lx', '14N')),
        'Lx': (np.cos(theta) * operator(spin_system, 'Lz', '14N') + np.sin(theta) * operator(spin_system, 'Lx', '14N')),
        'spins': ['14N'],
        'axis_units': 'kHz',
        'rf_pwr': 2 * np.pi * 55e3 / np.sin(theta),
        'rf_dur': 70e-6,
        'rf_frq': 86e3,
        'method': 'average',
        'verbose': 0,
    }

    # Simulation
    spectrum = singlerot(spin_system, overtone_pa, parameters, 'qnmr')

    # Phasing
    spectrum = np.exp(1j * 1.75) * spectrum

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    mas_valine_1()
