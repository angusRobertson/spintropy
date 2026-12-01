"""
Hartmann-Hahn matching condition test for a cross-polarisation
experiment between a proton and a 15N nucleus. A 2D scan of
power levels at a specific spinning rate.

Translated from cp_matching_3.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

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
    kxlabel,
    kylabel,
    operator,
    parfor,
    spinach_capture,
    state,
)
from spintropy.examples.nmr_solids.cp_match_intensity_2d import cp_match_intensity_2d


def cp_matching_3():
    """Hartmann-Hahn matching, 2D power scan."""

    # System specification
    sys = {'magnet': 9.394, 'isotopes': ['1H', '15N']}

    # Interactions
    inter = {
        'zeeman': {'scalar': [0.1495, 0.0000]},
        'coordinates': [
            np.array([-1.11551509, 1.65289357, -1.19927242]),
            np.array([-2.67552180, 0.95825426, 0.00000000]),
        ],
    }

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Algorithmic options
    sys['tols'] = {'inter_cutoff': 5.0, 'prox_cutoff': 4.0}
    sys['disable'] = ['trajlevel']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Relevant operators
    Nx = operator(spin_system, 'Lx', '15N')
    Ny = operator(spin_system, 'Ly', '15N')
    Hx = operator(spin_system, 'Lx', '1H')
    Hy = operator(spin_system, 'Ly', '1H')

    # Power levels
    powers = np.linspace(0e3, 50e3, 50)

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
    cp = np.zeros((len(powers), len(powers)))
    kfigure()
    for n in range(len(powers)):
        cp[n, :] = parfor(
            cp_match_intensity_2d, range(len(powers)), (parameters, powers, n, spin_system, cp_contact_hard)
        )

        # Plot as an image
        plt.clf()
        plt.imshow(cp, extent=[powers[0], powers[-1], powers[0], powers[-1]], origin='lower', aspect='auto')
        kxlabel(r'$^{1}$H spin-lock RF power, Hz')
        kylabel(r'$^{15}$N spin-lock RF power, Hz')
        plt.draw()
        plt.pause(0.01)

    plt.show()

    spinach_capture(cp=cp)


if __name__ == '__main__':
    cp_matching_3()
