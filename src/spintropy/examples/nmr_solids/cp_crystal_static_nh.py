"""
1H-15N cross-polarisation experiment in the doubly rotating
frame. Static single crystal simulation.

Translated from cp_crystal_static_nh.m

Calculation time: seconds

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
    crystal,
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
    operator,
    spinach_capture,
    state,
)


def cp_crystal_static_nh():
    """1H-15N cross-polarisation, static single crystal."""

    # System specification
    sys = {'magnet': 9.394, 'isotopes': ['15N', '1H']}

    # Interactions
    inter = {
        'zeeman': {'scalar': [0.00, 0.00]},
        'coordinates': [np.array([0.00, 0.00, 0.00]), np.array([0.00, 0.00, 1.05])],
        'temperature': 298,
    }

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment parameters
    parameters = {
        'irr_powers': np.vstack([5e4 * np.ones(100), 5e4 * np.ones(100)]),
        'irr_opers': [operator(spin_system, 'Ly', '1H'), operator(spin_system, 'Lx', '15N')],
        'exc_opers': [operator(spin_system, 'Lx', '1H'), operator(spin_system, 'Ly', '15N')],
        'coil': state(spin_system, 'Lx', '15N'),
        'time_steps': 1e-5 * np.ones(100),
        'needs': ['aniso_eq'],
        'spins': ['15N'],
        'orientation': [np.pi / 3, np.pi / 4, np.pi / 5],
    }

    # Simulation
    fid = crystal(spin_system, cp_contact_hard, parameters, 'nmr')

    # Plotting
    time_axis = np.concatenate([[0], np.cumsum(parameters['time_steps'])])
    kfigure()
    plt.plot(time_axis, np.real(fid))
    kgrid()
    kylabel(r'$S_{\rm{X}}$ expectation value on $^{15}N$')
    kxlabel('time, seconds')
    plt.xlim([time_axis[0], time_axis[-1]])
    plt.show()

    spinach_capture(time_axis=time_axis, fid=fid)


if __name__ == '__main__':
    cp_crystal_static_nh()
