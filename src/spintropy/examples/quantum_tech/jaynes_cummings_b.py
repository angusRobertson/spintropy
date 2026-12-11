"""
Jaynes-Cummings coupling between a spin and an electromagnetic
cavity mode with five population numbers included. A time-domain
simulation starting with transverse spin magnetisation and empty
cavity mode. Detected on the Lx operator of the spin and magnetic
field operator of the cavity mode.

Translated from jaynes_cummings_b.m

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
    klegend,
    ktitle,
    kxlabel,
    kylabel,
    scale_figure,
    spin,
    spinach_capture,
    state,
    traject,
)


def jaynes_cummings_b():
    """Jaynes-Cummings time-domain spin-cavity dynamics through the device context."""

    # Magnet field
    sys = {'magnet': 0.33}

    # System
    sys['isotopes'] = ['E', 'C5']

    # Cavity resonant with the electron
    # DIV: a56214568e5846cf73a2f5
    _, gamma_e, _ = spin('E')
    e_frq = -sys['magnet'] * gamma_e / (2 * np.pi)
    # DIV: 042fd9bd222a948c2dab26
    inter = {'modes': {}}
    inter['modes']['frqs'] = [None, e_frq]
    inter['modes']['exchange'] = [[None, None], [None, None]]
    inter['modes']['exchange'][0][1] = 2.828e6

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {'spins': ['E']}
    # KEEP: 71d91be5ed20160c721b21
    parameters['offset'] = 5e6
    parameters['rho0'] = state(spin_system, ['Lx', 'BL1'], [0, 1]) + state(spin_system, ['E', 'BL1'], [0, 1]) / 2
    parameters['sweep'] = 1e8
    parameters['npoints'] = 251

    # Trajectory through the device context
    traj = device(spin_system, traject, parameters, 'cavity')

    # Detection state, spin
    S = state(spin_system, ['Lx'], [0])

    # Detection state, cavity mode
    B = (state(spin_system, ['C'], [1]) - state(spin_system, ['A'], [1])) / 2j

    # Project out the observables
    # DIV: 93380179a3700694eb9d54
    traj_s = S.conj().T @ traj
    traj_c = B.conj().T @ traj

    # Plot the observables, time in microseconds
    time_axis = np.linspace(0, 2.5, 251)
    kfigure()
    scale_figure(np.array([2.0, 0.75]))
    plt.subplot(1, 2, 1)
    # DIV: 0467a955f317f8e0eb810f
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

    # Cavity energy level population evolution
    L1 = state(spin_system, ['E', 'BL1'], [0, 1])
    L2 = state(spin_system, ['E', 'BL2'], [0, 1])
    L3 = state(spin_system, ['E', 'BL3'], [0, 1])
    pop_1 = L1.conj().T @ traj
    pop_2 = L2.conj().T @ traj
    pop_3 = L3.conj().T @ traj

    # Plot the level populations
    kfigure()
    plt.plot(time_axis, np.real(np.vstack([pop_1, pop_2, pop_3])).T)
    kxlabel(r'time, $\mu$s')
    kylabel('population')
    kgrid()
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    ktitle('cavity level populations')
    klegend(['BL1', 'BL2', 'BL3'], loc='best')

    plt.show()

    spinach_capture(time_axis=time_axis, traj_s=traj_s, traj_c=traj_c, pop_1=pop_1, pop_2=pop_2, pop_3=pop_3)


if __name__ == '__main__':
    jaynes_cummings_b()
