"""
E-15N cross-polarization experiment in the doubly rotating
frame. Static powder simulation.

Translated from crosspol_powder_static_1.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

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
    powder,
    spinach_capture,
    state,
)


def crosspol_powder_static_1():
    """E-15N cross-polarisation, static powder simulation."""

    # System specification
    sys = {'magnet': 9.394, 'isotopes': ['15N', 'E']}

    # Interactions
    inter = {
        'zeeman': {'scalar': [0.00, 2.0023193043622]},
        'coordinates': [np.array([0.00, 0.00, 0.00]), np.array([0.00, 0.00, 10.05])],
        'temperature': 298,
    }

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment parameters
    parameters = {
        'irr_powers': np.array([5e4 * np.ones(100), 5e4 * np.ones(100)]),
        'irr_opers': [operator(spin_system, 'Ly', 'E'), operator(spin_system, 'Lx', '15N')],
        'exc_opers': [operator(spin_system, 'Lx', 'E'), operator(spin_system, 'Ly', '15N')],
        # Isotropic equilibrium is good enough here
        'needs': ['iso_eq'],
        'coil': state(spin_system, 'Lx', '15N'),
        'grid': 'rep_2ang_6400pts_sph',
        'time_steps': 1e-5 * np.ones(100),
        'spins': ['15N'],
    }

    # Simulation
    fid = powder(spin_system, cp_contact_hard, parameters, 'nmr')

    # Time axis generation
    t_axis = np.concatenate(([0], np.cumsum(parameters['time_steps'])))

    # Plotting
    kfigure()
    plt.plot(t_axis, np.real(fid))
    kgrid()
    kylabel(r'$S_{\rm{x}}$ expectation value on $^{15}$N')
    kxlabel('Contact pulse duration, seconds')
    plt.xlim([t_axis[0], t_axis[-1]])
    plt.show()

    spinach_capture(t_axis=t_axis, fid=fid)


if __name__ == '__main__':
    crosspol_powder_static_1()
