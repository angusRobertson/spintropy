"""
Cross-polarisation experiment in the doubly rotating frame. A single
nitrogen-15 and a single proton. Spinning powder simulation starting
from the thermal equilibrium using the grid-free version of the Fok-
ker-Planck formalism.

Translated from cp_contact_mas_nh_gridfree.m

Calculation time: minutes with a Tesla A100 GPU,
                  much longer otherwise.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    aanevzor@ncsu.edu

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import matplotlib.pyplot as plt

from spintropy import (
    basis,
    cp_contact_hard,
    create,
    gridfree,
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
    operator,
    spinach_capture,
    state,
)


def cp_contact_mas_nh_gridfree():
    """CP contact curve, MAS, 15N-1H, grid-free Fokker-Planck."""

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

    # Optional GPU arithmetic

    # sys['enable'] = ['gpu']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Relevant operators
    Nx = operator(spin_system, 'Lx', '15N')
    Ny = operator(spin_system, 'Ly', '15N')
    Hx = operator(spin_system, 'Lx', '1H')
    Hy = operator(spin_system, 'Ly', '1H')

    # MAS parameters
    parameters = {
        'rate': 10000,
        'axis': [np.sqrt(2 / 3), 0, np.sqrt(1 / 3)],
        'max_rank': 42,
        'spins': ['1H', '15N'],
        'irr_powers': np.vstack([5e4 * np.ones(100), 4e4 * np.ones(100)]),
        'irr_opers': [Hy, Nx],
        'exc_opers': [Hx, Ny],
        'needs': ['iso_eq'],
        'coil': state(spin_system, 'Lx', '15N'),
        'time_steps': 1e-5 * np.ones(100),
    }

    # Simulation
    fid = gridfree(spin_system, cp_contact_hard, parameters, 'nmr')

    # Plot the answer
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
    cp_contact_mas_nh_gridfree()
