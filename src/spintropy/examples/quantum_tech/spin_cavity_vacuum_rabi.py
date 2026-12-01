"""
Vacuum Rabi oscillation between an electron spin and a micro-
wave cavity mode in the Jaynes-Cummings approximation. This
is the one-spin limit of the spin-ensemble cavity experiments
of Schuster et al. and Kubo et al., Phys. Rev. Lett. 105,
140501 and 140502 (2010).

Translated from spin_cavity_vacuum_rabi.m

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
    add_citation,
    basis,
    create,
    device,
    hdot,
    kfigure,
    kgrid,
    klegend,
    ktitle,
    kxlabel,
    kylabel,
    spinach_capture,
    state,
    traject,
)


@add_citation('Schuster2010', 'Spin ensemble cavity coupling experiments')
@add_citation('Kubo2010', 'Spin ensemble cavity coupling experiments')
def spin_cavity_vacuum_rabi():
    """Vacuum Rabi oscillation between an electron spin and a microwave cavity mode."""

    # Magnet field
    sys = {'magnet': 0}

    # Particle specification
    sys['isotopes'] = ['E', 'C3']

    # Resonant cavity in the rotating frame
    # DIV: e76cbd2c2d8853e7fd3d27
    inter = {'modes': {'frqs': [None, 0]}}
    inter['modes']['exchange'] = [[None, None], [None, None]]
    inter['modes']['exchange'][0][1] = 8e6

    # Formalism and basis
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {'rho0': state(spin_system, ['ZL2', 'BL1'], [0, 1])}
    parameters['sweep'] = 1e9
    parameters['npoints'] = 501

    # Trajectory through the device context
    # DIV: 5dce7dde2ef23025c4fd7b
    traj = device(spin_system, traject, parameters, 'cavity')

    # Project out the spin and cavity excitation populations
    coil_s = state(spin_system, ['ZL2', 'E'], [0, 1])
    coil_c = state(spin_system, ['ZL1', 'BL2'], [0, 1])
    # DIV: 9eb27b881f8249939f9116
    pop_s = np.array([hdot(coil_s, rho) for rho in traj])
    pop_c = np.array([hdot(coil_c, rho) for rho in traj])

    # Validate visible excitation exchange
    if (np.max(np.real(pop_c)) < 0.95) or (np.min(np.real(pop_s)) > 0.05):
        raise RuntimeError('vacuum Rabi exchange is not visible.')

    # Validate population conservation in the active doublet
    if np.max(np.abs(np.real(pop_s + pop_c) - 1)) > 1e-6:
        raise RuntimeError('active-doublet population is not conserved.')

    # Plot the vacuum Rabi dynamics
    time_axis = np.linspace(0, 500, 501)
    kfigure()
    # DIV: d4514eaddac93d778c3e3d
    plt.plot(time_axis, np.real(np.vstack([pop_s, pop_c])).T, linewidth=1.5)
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    plt.ylim([-0.05, 1.05])
    kgrid()
    kxlabel('time, ns')
    kylabel('excitation population')
    ktitle('spin-cavity vacuum Rabi oscillation')
    klegend(['spin', 'cavity'], loc='best')
    plt.show()

    spinach_capture(time_axis=time_axis, pop_s=pop_s, pop_c=pop_c)


if __name__ == '__main__':
    spin_cavity_vacuum_rabi()
