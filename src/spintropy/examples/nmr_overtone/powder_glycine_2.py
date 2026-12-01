"""
Overtone detection 14N powder NMR spectrum of glycine, computed using
Fokker-Planck formalism. Glycine quadrupolar tensor data comes from
the paper by O'Dell and Ratcliffe:

           http://dx.doi.org/10.1016/j.cplett.2011.08.030

This simulation demonstrates that the spin state that gives rise to
the overtone signal in a static sample is the T2,-2 coherence.

Translated from powder_glycine_2.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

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
    overtone_a,
    plot_1d,
    powder,
    spinach_capture,
    state,
)


@add_citation('ODell2011', '14N overtone MAS NMR experiments')
def powder_glycine_2():
    """Overtone 14N powder NMR of glycine with T2,-2 initial state."""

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
    inter['damp_rate'] = 500

    # Algorithmic options
    sys['disable'] = ['krylov', 'trajlevel']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Magic angle
    theta = np.arctan(np.sqrt(2))

    # Spectrum setup
    parameters = {
        'grid': 'rep_2ang_6400pts_sph',
        'sweep': [0e3, 15e3],
        'npoints': 256,
        'zerofill': 256,
        'rho0': state(spin_system, 'T2,-2', '14N'),
        'coil': (np.cos(theta) * state(spin_system, 'Lz', '14N') + np.sin(theta) * state(spin_system, 'Lx', '14N')),
        'spins': ['14N'],
        'axis_units': 'kHz',
        'verbose': 0,
    }

    # Simulation
    spectrum = powder(spin_system, overtone_a, parameters, 'qnmr')

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    powder_glycine_2()
