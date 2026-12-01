"""
Cross-polarisation experiment in the doubly rotating frame. A single
nitrogen-15 in a bath of 8 protons scattered on a 2 Angstrom radius
sphere around it. Spinning powder simulation using a restricted Lio-
uville space up to, and including, three-spin correlations.

Translated from cp_contact_mas_nhh.m

Calculation time: minutes on NVidia Tesla A100, much longer on CPU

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
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
    operator,
    singlerot,
    spinach_capture,
    state,
)


def cp_contact_mas_nhh():
    """CP contact curve, MAS, 15N in 8 proton bath."""

    # System specification
    sys = {'magnet': 9.394, 'isotopes': ['1H', '1H', '1H', '1H', '1H', '1H', '1H', '1H', '15N']}

    # Interactions
    inter = {
        'zeeman': {'scalar': [0.6745, 1.0368, -0.1495, -0.3171, 0.7233, 0.4882, 3.2662, 0.0317, 0.0000]},
        'coordinates': [
            np.array([-2.51887819, -0.99807636, 0.87365165]),
            np.array([-2.54376425, 2.65945619, -1.20122894]),
            np.array([-1.11551509, 1.65289357, -1.19927242]),
            np.array([-2.54058796, 1.14568573, -2.07390040]),
            np.array([-4.50217572, 1.96708252, 0.00023756]),
            np.array([-4.50219487, 0.45407982, -0.87377011]),
            np.array([-2.54233875, 1.14692134, 2.07390117]),
            np.array([-1.11551334, 1.65103779, 1.20034313]),
            np.array([-2.67552180, 0.95825426, 0.00000000]),
        ],
        'temperature': 298,
    }

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-0', 'inter_level': 3}

    # Algorithmic options ('gpu' may be added to the enable list)
    sys['tols'] = {'inter_cutoff': 5.0, 'prox_cutoff': 4.0}
    sys['disable'] = ['trajlevel']
    sys['enable'] = ['greedy']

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
        'max_rank': 3,
        'irr_powers': np.vstack([5e4 * np.ones(100), 4e4 * np.ones(100)]),
        'spins': ['1H', '15N'],
        'irr_opers': [Hy, Nx],
        'exc_opers': [Hx, Ny],
        'needs': ['iso_eq'],
        'coil': state(spin_system, 'Lx', '15N'),
        'time_steps': 1e-5 * np.ones(100),
        'grid': 'rep_2ang_100pts_sph',
    }

    # Simulation
    fid = singlerot(spin_system, cp_contact_hard, parameters, 'nmr')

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
    cp_contact_mas_nhh()
