"""
Basic two-transmon system with Duffing model interactions
and a flip-flop coupling; coherence transfer from transmon
1 to transmon 2. GRAPE optimisation with a distribution
control powers and transmon offsets with a penalty on
excess power.

Translated from transmon_transfer.m

Calculation time: minutes.

MATLAB implementation author(s):

    c.musselwhite@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import norm as spnorm

from spintropy import (
    assume,
    basis,
    create,
    fmaxnewton,
    grape_xy,
    hamiltonian,
    operator,
    optimcon,
    sorensen,
    state,
)


def transmon_transfer():
    """Two coupled Duffing transmons, GRAPE coherence transfer between them."""

    # Magnet field
    sys = {'magnet': 0}

    # Particle specification
    sys['isotopes'] = ['T3', 'T5']

    # Rotating frame transmon parameters
    # DIV: 430ca11ec72ca7ec03a7eb
    inter = {'modes': {'frqs': [100e6, -200e6]}}
    # KEEP: 5b96c9a5656d46390d6994
    inter['modes']['anharms'] = [-10e6, -20e6]
    # DIV: 6e4c530b47814b02361a85
    inter['modes']['exchange'] = [[None, None], [None, None]]
    inter['modes']['exchange'][0][1] = 50e6

    # Formalism and basis
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Drift Hamiltonian from the declared interactions
    # DIV: 9f52d068516b31cde07fbe
    H, _ = hamiltonian(assume(spin_system, 'cavity'), 'comm')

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
    rho_init = rho_init / spnorm(rho_init, 'fro')
    rho_targ = rho_targ / spnorm(rho_targ, 'fro')

    # Clean up rounding errors
    rho_init = (rho_init + rho_init.conj().T) / 2
    rho_targ = (rho_targ + rho_targ.conj().T) / 2

    # Unit fidelity is Sorensen bound
    rho_targ = rho_targ / sorensen(rho_init, rho_targ)

    # Define control parameters
    control = {}

    # Isotopes
    control['isotopes'] = ['T3', 'T5']

    # Channel map
    control['channels'] = [1, 2]

    # Drift
    control['drifts'] = [[H]]

    # Controls
    control['operators'] = [C_A, C_B]

    # Offset operators
    control['off_ops'] = [O_A, O_B]

    # Offset distributions
    control['offsets'] = [np.linspace(-10e6, 10e6, 5), np.linspace(-10e6, 10e6, 5)]

    # Starting state
    control['rho_init'] = [rho_init]

    # Destination state
    control['rho_targ'] = [rho_targ]

    # Pulse power ensemble
    control['pwr_levels'] = 2 * np.pi * np.array([40e6, 45e6, 50e6, 55e6, 60e6]) * 5

    # Slice durations
    control['pulse_dt'] = 0.25e-9 * np.ones(200)

    # Penalties
    control['penalties'] = ['SNSA']

    # Penalty weights
    control['p_weights'] = 1.0

    # Optimisation method
    control['method'] = 'rbfgs'

    # Termination condition
    control['max_iter'] = 200

    # Plots during optimisation
    control['plotting'] = ['xy_controls', 'spectrogram', 'robustness']

    # Spinach housekeeping
    spin_system = optimcon(spin_system, control)

    # Initial guess - random
    pulse = (1 / 10) * np.random.randn(2, 200)

    # Run the optimisation, get normalised pulse
    # DIV: b0946c775f004f4e2d99bb
    fmaxnewton(spin_system, grape_xy, pulse)


if __name__ == '__main__':
    transmon_transfer()
