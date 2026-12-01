"""
Panoramic double rotation overtone 14N spectrum of glycine,
simulated as described in our paper (Figure 1B):

            http://dx.doi.org/10.1039/C5CP03266K

A short pulse with instrumentally inaccessible power is gi-
ven to make the excitation pattern uniform. Glycine quadru-
polar tensor data comes from O'Dell and Ratcliffe:

       http://dx.doi.org/10.1016/j.cplett.2011.08.030

Translated from dor_glycine.m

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
    doublerot,
    eeqq2nqi,
    kfigure,
    operator,
    overtone_pa,
    plot_1d,
    spinach_capture,
    state,
)


@add_citation('Haies2015b', '14N overtone NMR under double rotation')
@add_citation('ODell2011', '14N overtone MAS NMR experiments')
def dor_glycine():
    """Panoramic DOR overtone 14N spectrum of glycine."""

    # System specification
    sys = {'magnet': 14.1, 'isotopes': ['14N']}
    inter = {'coupling': {'matrix': [[None]]}}
    inter['coupling']['matrix'][0][0] = eeqq2nqi(1.18e6, 0.53, 1, np.array([0, 0, 0]))

    # Relaxation theory
    inter['relaxation'] = ['damp']
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'zero'
    inter['damp_rate'] = 100

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Algorithmic options
    sys['disable'] = ['krylov', 'trajlevel']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Magic angle
    theta = np.arctan(np.sqrt(2))

    # Experiment setup
    parameters = {
        'rate_outer': 1425,
        'rate_inner': 6950,
        'rank_outer': 5,
        'rank_inner': 5,
        'axis_outer': [np.sin(theta), 0, np.cos(theta)],
        'axis_inner': [np.sqrt(20 - 2 * np.sqrt(30)), 0, np.sqrt(15 + 2 * np.sqrt(30))],
        'grid': 'rep_2ang_200pts_sph',
        'sweep': [-2e4, 3e4],
        'npoints': 1024,
        'zerofill': 1024,
        'spins': ['14N'],
        'rho0': state(spin_system, 'Lz', '14N'),
        'coil': (np.cos(theta) * state(spin_system, 'Lz', '14N') + np.sin(theta) * state(spin_system, 'Lx', '14N')),
        'Lx': (np.cos(theta) * operator(spin_system, 'Lz', '14N') + np.sin(theta) * operator(spin_system, 'Lx', '14N')),
        'method': 'average',
        'rf_pwr': 2 * np.pi * 3.0e6,
        'rf_dur': 1.0e-6,
        'rf_frq': -10e3,
        'axis_units': 'kHz',
        'verbose': 0,
    }

    # Run the simulation
    spectrum = doublerot(spin_system, overtone_pa, parameters, 'qnmr')

    # Phasing
    spectrum = np.exp(1j * 1.49) * spectrum

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    dor_glycine()
