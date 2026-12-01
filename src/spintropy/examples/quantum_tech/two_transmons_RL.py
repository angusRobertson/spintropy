"""
Basic two-transmon system with Duffing model inter-
actions and coupling: Coherence transfer from transmon 1 to transmon 2.
System Hamiltonian and paramaters sourced from: https://doi.org/10.1088/2632-2153/ad4f4d

Translated from two_transmons_RL.m

MATLAB implementation author(s):

    c.musselwhite@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import norm as spnorm

from spintropy import add_citation, assume, basis, create, fmaxnewton, grape_xy, hamiltonian, operator, optimcon, state


@add_citation('Nguyen2024', 'Reinforcement learning transmon entangling gates')
def two_transmons_RL():
    """GRAPE coherence transfer from transmon 1 to transmon 2 in a Duffing model."""

    # Magnet field
    sys = {'magnet': 0}

    # Particle specification
    sys['isotopes'] = ['T3', 'T3']

    # Rotating frame transmon parameters
    # DIV: a97e3fea70a3acd6287346
    inter = {'modes': {'frqs': [-86.6e6, 0]}}
    inter['modes']['anharms'] = [-310.5e6, -313.9e6]
    inter['modes']['exchange'] = [[None, None], [None, None]]
    inter['modes']['exchange'][0][1] = 2.2e6

    # Formalism and basis
    bas = {'formalism': 'zeeman-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Drift Hamiltonian from the declared interactions
    # DIV: e5b22df5b3a12518eec90d
    H, _ = hamiltonian(assume(spin_system, 'cavity'))

    # Get elementary operators
    CrA = operator(spin_system, 'C', 0)
    AnA = operator(spin_system, 'A', 0)
    CrB = operator(spin_system, 'C', 1)
    AnB = operator(spin_system, 'A', 1)

    # Build control operators
    C_A = (CrA + AnA) / 2
    C_B = (CrB + AnB) / 2

    # Build offset operators
    O_A = operator(spin_system, 'N', 0)
    O_B = operator(spin_system, 'N', 1)

    # Build source and destination states
    rho_init = state(spin_system, ['C', 'BL1'], [0, 1]) + state(spin_system, ['A', 'BL1'], [0, 1])
    rho_targ = state(spin_system, ['BL1', 'C'], [0, 1]) + state(spin_system, ['BL1', 'A'], [0, 1])

    # Normalise the source and destination states
    rho_init = rho_init / spnorm(rho_init, 'fro')
    rho_targ = rho_targ / spnorm(rho_targ, 'fro')

    # Define control parameters
    control = {}

    # Isotopes
    # DIV: 909caf51317b89959ffa3d
    control['isotopes'] = ['T3']

    # Channel map
    control['channels'] = [1, 1]

    # Drift
    control['drifts'] = [[H]]

    # Controls
    control['operators'] = [C_A, C_B]

    # Offset operator
    control['off_ops'] = [O_A, O_B]

    # Offset distribution
    control['offsets'] = [np.linspace(-200, 200, 5), np.linspace(-200, 200, 5)]

    # Starting state
    control['rho_init'] = [rho_init]

    # Destination state
    control['rho_targ'] = [rho_targ]

    # Pulse power ensemble
    control['pwr_levels'] = 2 * np.pi * np.array([100e6, 150e6, 200e6, 250e6, 300e6])

    # Slice durations
    control['pulse_dt'] = 1e-9 * np.ones(300)

    # Penalties
    control['penalties'] = ['NS']

    # Penalty weights
    control['p_weights'] = 0.1

    # Optimisation method
    control['method'] = 'goodwin'

    # Termination condition
    control['max_iter'] = 5

    # Plots during optimisation
    control['plotting'] = ['xy_controls', 'spectrogram', 'robustness']

    # Spinach housekeeping
    spin_system = optimcon(spin_system, control)

    # Initial guess - random
    pulse = (1 / 8) * np.random.randn(2, 300)

    # Run the optimisation, get normalised pulse
    fmaxnewton(spin_system, grape_xy, pulse)


if __name__ == '__main__':
    two_transmons_RL()
