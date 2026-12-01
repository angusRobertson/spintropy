"""
Longitudinal spin-phonon coupling producing spin coherence
modulation and spin-conditioned displacement of a quantised
vibrational mode. This is a minimal Weyl-algebra version of
strain-modulated spin Hamiltonians used for NV-centre and
molecular spin-phonon dynamics. Both observables come from a
single trajectory: the drift commutes with the spin projec-
tion operator, so the coherence and the population sectors
of the initial condition evolve and are detected without
mixing.

Translated from spin_phonon_dephasing.m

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
    hdot,
    kfigure,
    kgrid,
    ktitle,
    kxlabel,
    kylabel,
    scale_figure,
    spinach_capture,
    state,
    traject,
)


def spin_phonon_dephasing():
    """Longitudinal spin-phonon coupling producing spin coherence modulation."""

    # Magnet field
    sys = {'magnet': 0}

    # Particle specification
    sys['isotopes'] = ['E', 'V7']

    # Phonon mode with a longitudinal coupling
    # DIV: 7db4fbdce7f513f723c7a3
    inter = {'modes': {}}
    inter['modes']['frqs'] = [None, 20e6]
    inter['modes']['longitudinal'] = [[None, None], [None, None]]
    inter['modes']['longitudinal'][0][1] = 4e6 * np.sqrt(2)

    # Formalism and basis
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    # KEEP: 2eee8ec41d3f33bfd8a5f1
    parameters = {'sweep': 5e8, 'npoints': 501}
    parameters['rho0'] = state(spin_system, ['Lx', 'BL1'], [0, 1]) + state(spin_system, ['ZL2', 'BL1'], [0, 1])

    # Trajectory through the device context
    # DIV: b9db2bd1e73394daca5722
    traj = device(spin_system, traject, parameters, 'spin-phonon')

    # Project out the spin coherence and the conditional displacement
    coil_s = state(spin_system, 'Lx', 0)
    coil_q = state(spin_system, 'C', 1) + state(spin_system, 'A', 1)
    # DIV: 9d0844d0b0b87ef6074a24
    traj_s = np.array([hdot(coil_s, rho) for rho in traj])
    traj_q = np.array([hdot(coil_q, rho) for rho in traj])

    # Validate visible oscillator displacement
    # DIV: e5a8d9da7274d8ed162d46
    if np.max(np.abs(np.real(traj_q))) < 0.2:
        raise RuntimeError('spin-conditioned displacement is not visible.')

    # Validate visible spin coherence modulation
    if (np.max(np.real(traj_s)) - np.min(np.real(traj_s))) < 0.02:
        raise RuntimeError('spin coherence modulation is not visible.')

    # Plot the coupled dynamics
    # DIV: dca17d58b131a3f3684040
    time_axis = np.linspace(0, 1.0, 501)
    kfigure()
    scale_figure(np.array([2.0, 0.75]))
    plt.subplot(1, 2, 1)
    plt.plot(time_axis, np.real(traj_s), linewidth=1.5)
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    kxlabel(r'time, $\mu$s')
    kylabel('$S_X$')
    ktitle('spin coherence')
    plt.subplot(1, 2, 2)
    plt.plot(time_axis, np.real(traj_q), linewidth=1.5)
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    kxlabel(r'time, $\mu$s')
    kylabel('$a+a^+$')
    ktitle('conditional displacement')

    plt.show()

    # DIV: f2f02835fa701d7ba86e3e
    spinach_capture(time_axis=time_axis, traj_s=traj_s, traj_q=traj_q)


if __name__ == '__main__':
    spin_phonon_dephasing()
