"""
Resonant excitation swap between an electron spin and a
quantised phonon mode. The model is the spin-phonon Jaynes-
Cummings limit used in mechanical spin-qubit proposals such
as Rabl et al., Nature Physics 6, 602 (2010).

Translated from spin_phonon_swap.m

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


@add_citation('Rabl2010', 'Spin-phonon Jaynes-Cummings coupling model')
def spin_phonon_swap():
    """Resonant excitation swap between an electron spin and a quantised phonon mode."""

    # Magnet field
    sys = {'magnet': 0}

    # Particle specification
    sys['isotopes'] = ['E', 'V3']

    # Resonant phonon mode in the rotating frame
    # DIV: e3d89e5c8b6786aa379802
    inter = {'modes': {'frqs': [None, 0]}}
    # DIV: d11224f7bcd83c3327255b
    inter['modes']['exchange'] = [[None, None], [None, None]]
    inter['modes']['exchange'][0][1] = 4e6

    # Formalism and basis
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {'rho0': state(spin_system, ['ZL2', 'BL1'], [0, 1])}
    parameters['sweep'] = 1e9
    parameters['npoints'] = 801

    # Trajectory, 'cavity' is the set that keeps spin-mode exchange
    traj = device(spin_system, traject, parameters, 'cavity')

    # Project out the spin and phonon excitation populations
    coil_s = state(spin_system, ['ZL2', 'E'], [0, 1])
    coil_v = state(spin_system, ['ZL1', 'BL2'], [0, 1])
    # DIV: bf5518e4619aaab828190d
    pop_s = np.array([hdot(coil_s, rho) for rho in traj])
    pop_v = np.array([hdot(coil_v, rho) for rho in traj])

    # Validate visible excitation exchange
    # DIV: cd5f37ff514b12aa5f3a3d
    if (np.max(np.real(pop_v)) < 0.95) or (np.min(np.real(pop_s)) > 0.05):
        raise RuntimeError('spin-phonon exchange is not visible.')

    # Validate population conservation in the active doublet
    if np.max(np.abs(np.real(pop_s + pop_v) - 1)) > 1e-6:
        raise RuntimeError('active-doublet population is not conserved.')

    # Plot the swap dynamics
    # DIV: 82c703ad2180a4b7dbaffb
    time_axis = np.linspace(0, 800, 801)
    kfigure()
    plt.plot(time_axis, np.real(np.vstack([pop_s, pop_v])).T, linewidth=1.5)
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    plt.ylim([-0.05, 1.05])
    kgrid()
    kxlabel('time, ns')
    kylabel('excitation population')
    ktitle('spin-phonon excitation swap')
    klegend(['spin', 'phonon'], loc='best')

    plt.show()

    # DIV: 3399e5f03fa18f6ef7be84
    spinach_capture(time_axis=time_axis, pop_s=pop_s, pop_v=pop_v)


if __name__ == '__main__':
    spin_phonon_swap()
