"""
Hartmann-Hahn matching condition test for a cross-polarisation
experiment between a proton and a 15N nucleus in the presence of
conformational exchange between two geometries that differ by
90 degrees in the N-H vector direction.

Translated from cp_matching_4.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    mariagrazia.concilio@sjtu.edu.cn

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import matplotlib.pyplot as plt

from spintropy import (
    basis,
    cp_contact_hard,
    create,
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
    operator,
    parfor,
    spinach_capture,
    state,
)
from spintropy.examples.nmr_solids.cp_match_intensity import cp_match_intensity


def cp_matching_4():
    """Hartmann-Hahn matching with conformational exchange."""

    # System specification
    sys = {'magnet': 9.394, 'isotopes': ['1H', '15N', '1H', '15N']}

    # Interactions
    inter = {
        'zeeman': {'scalar': [0.0, 0.0, 0.0, 0.0]},
        'coordinates': [np.array([0, 0, 0]), np.array([0, 0, 2]), np.array([0, 0, 0]), np.array([0, 2, 0])],
    }

    # Chemical exchange
    inter['chem'] = {'parts': [[0, 1], [2, 3]], 'rates': np.array([[-5000, +5000], [+5000, -5000]]), 'concs': [1, 1]}

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Relevant operators
    Nx = operator(spin_system, 'Lx', '15N')
    Ny = operator(spin_system, 'Ly', '15N')
    Hx = operator(spin_system, 'Lx', '1H')
    Hy = operator(spin_system, 'Ly', '1H')

    # Power levels
    powers = np.linspace(20e3, 80e3, 60)

    # Experiment parameters
    parameters = {
        'rate': 10000,
        'axis': [np.sqrt(2 / 3), 0, np.sqrt(1 / 3)],
        'max_rank': 3,
        'spins': ['1H', '15N'],
        'irr_opers': [Hx, Nx],
        'exc_opers': [0 * Hy, 0 * Ny],
        'rho0': state(spin_system, 'Lx', '1H'),
        'coil': state(spin_system, 'Lx', '15N'),
        'time_steps': 4e-5 * np.ones(10),
        'grid': 'rep_2ang_200pts_oct',
    }

    # Loop over power levels
    cp = np.zeros(60)
    cp[:] = parfor(cp_match_intensity, range(60), (parameters, powers, 50e3, spin_system, cp_contact_hard))

    # Plotting
    kfigure()
    plt.plot(powers / 1e3, cp)
    kylabel(r'$^{15}$N signal, a.u.')
    kgrid()
    kxlabel(r'$^{1}$H spin-lock RF power, kHz')
    plt.show()

    spinach_capture(powers=powers, cp=cp)


if __name__ == '__main__':
    cp_matching_4()
