"""
Overtone detection 14N magic angle spinning NMR spectrum of glycine,
computed using Fokker-Planck formalism. Glycine quadrupolar tensor
data comes from the paper by O'Dell and Ratcliffe:

           http://dx.doi.org/10.1016/j.cplett.2011.08.030

Simulation parameters are set to reproduce Figure 3b from our paper
on the subject:

               http://dx.doi.org/10.1039/C4CP03994G

Translated from mas_glycine_1.m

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


@add_citation('ODell2011', '14N overtone MAS NMR experiments')
@add_citation('Haies2015a', '14N overtone NMR quadrupolar parameters')
def mas_glycine_1():
    """Overtone 14N MAS NMR spectrum of glycine."""

    # System specification
    sys = {'magnet': 14.1, 'isotopes': ['14N']}
    inter = {'coupling': {'matrix': [[None]]}}
    inter['coupling']['matrix'][0][0] = eeqq2nqi(1.18e6, 0.53, 1, np.array([0, 0, 0]))
    inter['zeeman'] = {'scalar': [32.4]}

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Relaxation theory
    inter['relaxation'] = ['damp']
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'zero'
    inter['damp_rate'] = 300

    # Algorithmic options
    sys['disable'] = ['krylov', 'trajlevel']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Magic angle
    theta = np.arctan(np.sqrt(2))

    # Spectrum setup
    parameters = {
        'max_rank': 6,
        'axis': [np.sqrt(2 / 3), 0, np.sqrt(1 / 3)],
        'rate': -19840,
        'grid': 'rep_2ang_6400pts_sph',
        'sweep': [44e3, 52e3],
        'npoints': 256,
        'zerofill': 256,
        'rho0': state(spin_system, 'Lz', '14N'),
        'coil': (np.cos(theta) * state(spin_system, 'Lz', '14N') + np.sin(theta) * state(spin_system, 'Lx', '14N')),
        'Lx': (np.cos(theta) * operator(spin_system, 'Lz', '14N') + np.sin(theta) * operator(spin_system, 'Lx', '14N')),
        'spins': ['14N'],
        'axis_units': 'kHz',
        'rf_pwr': 2 * np.pi * 55e3 / np.sin(theta),
        'rf_dur': 260e-6,
        'rf_frq': 48e3,
        'method': 'average',
        'verbose': 0,
    }

    # Simulation
    spectrum = singlerot(spin_system, overtone_pa, parameters, 'qnmr')

    # Phasing
    spectrum = np.exp(1j * 1.35) * spectrum

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    mas_glycine_1()
