"""
An exchange-coupled two-electron system with the electrons having
independent Jaynes-Cummings couplings to the same mode of an
electromagnetic cavity. A time-domain simulation starting with
transverse spin magnetisation and empty cavity mode. Detected on
the Lx operator of the spin and magnetic field operator of the
cavity mode.

Translated from jaynes_cummings_c.m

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
    create,
    device,
    kfigure,
    kgrid,
    ktitle,
    kxlabel,
    kylabel,
    scale_figure,
    spin,
    spinach_capture,
    state,
    traject,
)


def jaynes_cummings_c():
    """Two-electron Jaynes-Cummings dynamics with exchange coupling."""

    # Magnet field
    sys = {'magnet': 0.33}

    # System
    sys['isotopes'] = ['E', 'E', 'C5']

    # Exchange coupling between the electrons
    # DIV: 0b55e4e664e4ca08a696f3
    inter = {'coupling': {'scalar': [[None] * 3 for _ in range(3)]}}
    inter['coupling']['scalar'][0][1] = 5e6

    # Cavity resonant with the electrons
    # DIV: 5a1f1513640f1a92f32874
    e_frq = -sys['magnet'] * spin('E')[1] / (2 * np.pi)
    inter['modes'] = {'frqs': [None, None, e_frq]}
    inter['modes']['exchange'] = [[None] * 3 for _ in range(3)]
    # KEEP: c7d30aa52c392f8ce4aa38
    inter['modes']['exchange'][0][2] = 2.828e6
    inter['modes']['exchange'][1][2] = 2.728e6

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {'spins': ['E']}
    # KEEP: c4ccc7852aeb73291c505f
    parameters['offset'] = 5e6
    parameters['rho0'] = state(spin_system, ['Lx', 'BL1'], [0, 2]) + state(spin_system, ['Lx', 'BL1'], [1, 2])
    parameters['sweep'] = 1e8
    parameters['npoints'] = 251

    # Trajectory through the device context
    # DIV: 080f50f8e9d97a216fe096
    traj = device(spin_system, traject, parameters, 'cavity')

    # Detection state, spins
    S = state(spin_system, ['Lx'], [0]) + state(spin_system, ['Lx'], [1])

    # Detection state, cavity mode
    B = (state(spin_system, ['C'], [2]) - state(spin_system, ['A'], [2])) / 2j

    # Project out the observables
    # DIV: 424edfe0b489c07db15564
    traj_s = S.conj().T @ traj
    traj_c = B.conj().T @ traj

    # Plot the observables, time in microseconds
    time_axis = np.linspace(0, 2.5, 251)
    kfigure()
    scale_figure(np.array([2.0, 0.75]))
    plt.subplot(1, 2, 1)
    # DIV: 93256c3cf688b7d810b245
    plt.plot(time_axis, np.real(traj_s).ravel())
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    kxlabel(r'time, $\mu$s')
    kylabel(r'$S_{X}$ of the spin')
    ktitle('spin dynamics')
    plt.subplot(1, 2, 2)
    plt.plot(time_axis, np.real(traj_c).ravel())
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    kxlabel(r'time, $\mu$s')
    kylabel(r'$(a^{+}-a)/2i$ of the mode')
    ktitle('cavity mode dynamics')

    plt.show()

    spinach_capture(time_axis=time_axis, traj_s=traj_s, traj_c=traj_c)


if __name__ == '__main__':
    jaynes_cummings_c()
