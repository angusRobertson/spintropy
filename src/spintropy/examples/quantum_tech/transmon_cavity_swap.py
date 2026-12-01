"""
Vacuum Rabi swap between a transmon and a microwave cavity
mode, both represented by truncated bosonic Weyl algebras.
This is the circuit-QED Jaynes-Cummings limit of Blais et
al., Rev. Mod. Phys. 93, 025005 (2021).

Translated from transmon_cavity_swap.m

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


@add_citation('Blais2021', 'Circuit QED Jaynes-Cummings model')
def transmon_cavity_swap():
    """Vacuum Rabi swap between a transmon and a microwave cavity mode."""

    # Magnet field
    sys = {'magnet': 0}

    # Particle specification
    sys['isotopes'] = ['T3', 'C3']

    # Resonant transmon-cavity pair in the rotating frame
    # DIV: 2477f55dcaaea1585ae87f
    inter = {'modes': {}}
    inter['modes']['frqs'] = [0, 0]
    inter['modes']['anharms'] = [-250e6, None]
    # DIV: 5408ca24355b4afa826713
    inter['modes']['exchange'] = [[None, None], [None, None]]
    inter['modes']['exchange'][0][1] = 20e6

    # Formalism and basis
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    # DIV: 6748b42a5ba82a482c930e
    parameters = {}
    parameters['rho0'] = state(spin_system, ['BL2', 'BL1'], [0, 1])
    parameters['sweep'] = 2e9
    parameters['npoints'] = 301

    # Trajectory through the device context
    traj = device(spin_system, traject, parameters, 'cavity')

    # Project out the transmon and cavity excitation populations
    coil_t = state(spin_system, ['BL2', 'E'], [0, 1])
    coil_c = state(spin_system, ['E', 'BL2'], [0, 1])
    # DIV: 1a6fa04beec8e456412e99
    pop_t = np.array([hdot(coil_t, rho) for rho in traj])
    pop_c = np.array([hdot(coil_c, rho) for rho in traj])

    # Validate visible excitation exchange
    # KEEP: 8be31f3e32c276a4397a55
    if (np.max(np.real(pop_c)) < 0.95) or (np.min(np.real(pop_t)) > 0.05):
        raise RuntimeError('transmon-cavity exchange is not visible.')

    # Validate population conservation in the active doublet
    if np.max(np.abs(np.real(pop_t + pop_c) - 1)) > 1e-6:
        raise RuntimeError('active-doublet population is not conserved.')

    # Plot the swap dynamics
    # DIV: 62b3a2e037295f28716037
    time_axis = np.linspace(0, 150, 301)
    kfigure()
    plt.plot(time_axis, np.real(np.column_stack([pop_t, pop_c])), linewidth=1.5)
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    kxlabel('time, ns')
    kylabel('excitation population')
    ktitle('transmon-cavity vacuum Rabi swap')
    klegend(['transmon', 'cavity'], loc='best')

    # DIV: d7226a9e68e4628a049c76
    plt.show()

    # DIV: 2efaae9c390381ccab47d1
    spinach_capture(time_axis=time_axis, pop_t=pop_t, pop_c=pop_c)


if __name__ == '__main__':
    transmon_cavity_swap()
