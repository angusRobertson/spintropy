"""
Two-photon transition in a four-level Duffing transmon. The drive
carrier is placed halfway between the 0-1 and 1-2 transition
frequencies, where neither single-photon transition is resonant,
and GRAPE finds a pulse that moves the population from the ground
state into the second excited state through a virtual intermediate
state. Model and parameters from Example 2 of the GRAPE_SCQ package.

Translated from transmon_two_photon.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import norm as spnorm

import matplotlib.pyplot as plt

from spintropy import (
    assume,
    basis,
    create,
    fmaxnewton,
    grape_xy,
    hamiltonian,
    kfigure,
    kgrid,
    klegend,
    ktitle,
    kxlabel,
    kylabel,
    operator,
    optimcon,
    propagator,
    spinach_capture,
    state,
)


def transmon_two_photon():
    """Two-photon transition into the second excited state of a four-level Duffing transmon."""

    # Magnet field
    sys = {'magnet': 0}

    # Particle specification
    sys['isotopes'] = ['T4']

    # Transmon detuning from the carrier and anharmonicity
    inter = {'modes': {'frqs': [100e6], 'anharms': [-200e6]}}

    # Formalism and basis
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Drift Hamiltonian from the declared interactions
    H, _ = hamiltonian(assume(spin_system, 'cavity'))

    # Quadrature control operators of the transmon mode
    Cr = operator(spin_system, 'C', 0)
    An = operator(spin_system, 'A', 0)
    Cx = (Cr + An) / 2
    Cy = 1j * (Cr - An) / 2

    # Build source and destination states
    rho_init = state(spin_system, 'BL1', 0)
    rho_targ = state(spin_system, 'BL3', 0)
    # DIV: 50a63266a1b629d94ecbd4
    rho_init = rho_init / spnorm(rho_init, 'fro')
    rho_targ = rho_targ / spnorm(rho_targ, 'fro')

    # Define control parameters
    control = {}
    control['isotopes'] = ['T4']
    control['channels'] = [1, 1]
    control['drifts'] = [[H]]
    control['operators'] = [Cx, Cy]
    control['rho_init'] = [rho_init]
    control['rho_targ'] = [rho_targ]
    control['pwr_levels'] = 2 * np.pi * 100e6
    control['pulse_dt'] = 1e-10 * np.ones(200)
    control['penalties'] = ['NS']
    control['p_weights'] = 0.001
    control['method'] = 'lbfgs'
    control['max_iter'] = 200

    # Plots during optimisation
    control['plotting'] = ['xy_controls']

    # Spinach housekeeping
    spin_system = optimcon(spin_system, control)

    # Smooth deterministic initial guess
    # KEEP: 295182d7cd5919d761773d
    slice_num = np.arange(1, 201)
    guess = np.vstack([0.1 * np.sin(np.pi * slice_num / 200), 0.3 * np.cos(np.pi * slice_num / 200)])

    # Run the optimisation, get normalised pulse
    pulse, _ = fmaxnewton(spin_system, grape_xy, guess)

    # Propagate the optimal pulse and record populations
    dts = spin_system['control']['pulse_dt']
    nslices = dts.size
    # DIV: dbb9d1ca901a264b7a7118
    pwr_level = spin_system['control']['pwr_levels'][0]
    rho = rho_init
    pops = np.zeros((4, nslices + 1))
    pops[:, 0] = np.real(rho.diagonal())
    for n in range(nslices):
        slice_ham = H + pwr_level * (pulse[0, n] * Cx + pulse[1, n] * Cy)
        P = propagator(spin_system, slice_ham, dts[n])
        rho = P @ rho @ P.conj().T
        pops[:, n + 1] = np.real(rho.diagonal())

    # Validate the two-photon transfer
    # KEEP: ee2ff81dc7350d67300ecc
    if pops[2, -1] < 0.99:
        raise RuntimeError('two-photon transfer into the second excited state failed.')

    # Plot the level populations under the optimal pulse
    # DIV: 33dddfecea2e85162ee1da
    kfigure()
    plt.plot(1e9 * np.concatenate([[0], np.cumsum(dts)]), pops.T, linewidth=1.5)
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    kxlabel('time, ns')
    kylabel('level populations')
    ktitle('two-photon transition')
    klegend([r'$|0\rangle$', r'$|1\rangle$', r'$|2\rangle$', r'$|3\rangle$'], loc='best')

    plt.show()

    spinach_capture(pulse=pulse, pops=pops)


if __name__ == '__main__':
    transmon_two_photon()
