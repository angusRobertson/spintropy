"""
GRAPE population transfer between the two lowest levels of a Duf-
fing transmon in the rotating frame of the drive, with the two tra-
jectory cost terms of Chapter 3 of Yunwei Lu's PhD thesis (North-
western University, 2026): a running penalty on the population of
the leakage levels above the qubit subspace, and the fidelity ave-
raged over the pulse nodes rather than taken at the last node. The
pulse is short enough for the leakage levels to be within the drive
bandwidth; the penalty keeps them empty at a small cost in fidelity,
the time-averaged fidelity brings the population to the target ear-
ly in the pulse, and the two terms may be combined.

Translated from transmon_grape_leakage.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from copy import deepcopy

import numpy as np

import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    assume,
    basis,
    create,
    fmaxnewton,
    grape_xy,
    hamiltonian,
    int2str,
    kfigure,
    kgrid,
    klegend,
    kxlabel,
    kylabel,
    operator,
    optimcon,
    propagator,
    state,
)


@add_citation('Lu2026', 'Superconducting qubit control and coherence engineering')
def transmon_grape_leakage():
    """GRAPE population transfer on a Duffing transmon with trajectory cost terms."""

    # Magnet field
    sys = {'magnet': 0}

    # Four-level transmon on resonance with its drive
    sys['isotopes'] = ['T4']
    # DIV: c1b2ee9d2e062d96960ed7
    inter = {'modes': {}}
    inter['modes']['frqs'] = [0]
    inter['modes']['anharms'] = [-200e6]

    # Formalism and basis
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Rotating frame drift Hamiltonian
    # DIV: 89d4f68b582b8a43ac6c16
    H, _ = hamiltonian(assume(spin_system, 'labframe'))

    # Quadrature control operators
    Cr = operator(spin_system, 'C', 0)
    An = operator(spin_system, 'A', 0)
    ops = [(Cr + An) / 2, 1j * (Cr - An) / 2]

    # Ground and first excited transmon levels
    rho_init = state(spin_system, ['BL1'], [0])
    rho_targ = state(spin_system, ['BL2'], [0])

    # Projector onto the leakage levels
    leak_proj = state(spin_system, ['BL3'], [0]) + state(spin_system, ['BL4'], [0])

    # Power level and time grid, 6 ns in 24 steps
    pwr_level = 2 * np.pi * 200e6
    pulse_dt = 0.25e-9 * np.ones(24)

    # Common control parameters
    common = {}
    common['isotopes'] = ['T4']
    common['channels'] = [1, 1]
    common['drifts'] = [[H]]
    common['operators'] = ops
    common['rho_init'] = [rho_init]
    common['rho_targ'] = [rho_targ]
    common['pwr_levels'] = pwr_level
    common['pulse_dt'] = pulse_dt
    common['penalties'] = ['NS']
    common['p_weights'] = 0.001
    common['method'] = 'lbfgs'
    common['max_iter'] = 300
    common['plotting'] = []

    # Trajectory cost term variants
    variants = [
        'final fidelity',
        'leakage penalty',
        'time-averaged fidelity',
        'time-averaged fidelity, leakage penalty',
    ]

    # Preallocate fidelity and leakage population trajectories
    fid_traj = np.zeros((4, 24))
    leak_traj = np.zeros((4, 24))

    # Random initial guess
    # DIV: 0750f70e76a4896346f32b
    np.random.seed(1)
    guess = 0.3 * np.random.randn(2 * 24).reshape((2, 24), order='F')

    # Loop over the cost term variants
    for v in range(4):
        # Trajectory cost terms on top of the common parameters
        # DIV: 9d47a95c1558cd361532aa
        control = deepcopy(common)
        if v in (1, 3):
            control['traj_pen'] = [leak_proj]
        if v in (2, 3):
            control['fid_type'] = 'average'

        # Spinach housekeeping
        spin_system = optimcon(spin_system, control)

        # Run the optimisation, get normalised pulse
        # DIV: f6a684f7dff84a417c4ebe
        pulse, _ = fmaxnewton(spin_system, grape_xy, guess)

        # Fidelity and leakage population at every node by direct propagation
        rho = rho_init
        for n in range(24):
            slice_ham = H + pwr_level * (pulse[0, n] * ops[0] + pulse[1, n] * ops[1])
            P = propagator(spin_system, slice_ham, pulse_dt[n])
            rho = P @ rho @ P.conj().T
            fid_traj[v, n] = np.real(np.trace(rho_targ.conj().T @ rho))
            leak_traj[v, n] = np.real(np.trace(leak_proj.conj().T @ rho))

        # Report the outcome
        # DIV: be8d4576105ff36bc7b0ae
        first_node = np.flatnonzero(fid_traj[v, :] > 0.9)[:1] + 1
        print(
            variants[v].ljust(40)
            + ' final fidelity '
            + f'{fid_traj[v, -1]:.4f}'
            + ', first node above 0.9 fidelity '
            + int2str(first_node)
            + ', mean leakage population '
            + f'{np.mean(leak_traj[v, :]):.4f}'
            + ', peak leakage population '
            + f'{np.max(leak_traj[v, :]):.4f}'
        )

    # Validate the optimisations
    if np.any(fid_traj[:, -1] < 0.99):
        raise RuntimeError('GRAPE optimisation did not converge.')
    if (np.mean(leak_traj[1, :]) > np.mean(leak_traj[0, :])) or (np.mean(leak_traj[3, :]) > np.mean(leak_traj[2, :])):
        raise RuntimeError('leakage penalty did not reduce the leakage population.')
    # KEEP: 06505035d58fd255bdb442
    averaged_node_later = (np.flatnonzero(fid_traj[2, :] > 0.9)[:1] + 1) > (
        np.flatnonzero(fid_traj[0, :] > 0.9)[:1] + 1
    )
    if averaged_node_later.size > 0 and np.all(averaged_node_later):
        raise RuntimeError('time-averaged fidelity did not bring the target forward.')

    # Plot the fidelity trajectories
    # DIV: 6bedb6bee4b6d8beccbf56
    time_axis = 1e9 * np.cumsum(pulse_dt)
    kfigure()
    plt.subplot(1, 2, 1)
    plt.plot(time_axis, fid_traj.T)
    kgrid()
    kxlabel('time, ns')
    kylabel('transfer fidelity')
    klegend(variants, loc='lower right')

    # Plot the leakage population trajectories
    plt.subplot(1, 2, 2)
    plt.plot(time_axis, leak_traj.T)
    kgrid()
    kxlabel('time, ns')
    kylabel('leakage population')
    klegend(variants, loc='upper left')

    plt.show()


if __name__ == '__main__':
    transmon_grape_leakage()
