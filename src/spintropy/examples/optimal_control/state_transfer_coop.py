"""
Optimal control pulse optimisation for state-to-state transfer in a
quadrupolar 14N spin at a fixed orientation and power level.

Two pulses are optimised cooperatively, so that the sum of the outcomes
only contains the target state, and no impurities.

Translated from state_transfer_coop.m

Calculation time: minutes.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from scipy.sparse.linalg import norm as spnorm

from spintropy import (
    create,
    basis,
    state,
    operator,
    assume,
    hamiltonian,
    carrier,
    rotframe,
    orientation,
    eeqq2nqi,
    optimcon,
    fmaxnewton,
    grape_coop,
)


def state_transfer_coop():
    """Cooperative GRAPE for 14N quadrupolar state transfer."""

    # Magnet field
    sys = {'magnet': 14.1}

    # Isotopes
    sys['isotopes'] = ['14N']

    # Glycine NQI, random orientation
    euler_angles = [1.0, 2.0, 3.0]
    inter = {'coupling': {'matrix': [[None]]}}
    inter['coupling']['matrix'][0][0] = eeqq2nqi(1.18e6, 0.53, 1, euler_angles)

    # Glycine 14N chemical shift
    inter['zeeman'] = {'scalar': [32.4]}

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Run Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Set up and normalise the initial state
    rho_init = state(spin_system, 'T1,0', '14N')
    rho_init = rho_init / spnorm(rho_init)

    # Set up and normalise the target state
    rho_targ = state(spin_system, 'T2,0', '14N')
    rho_targ = rho_targ / spnorm(rho_targ)

    # Spin system assumptions
    spin_system = assume(spin_system, 'qnmr')

    # Get the drift Hamiltonian
    Iso, Q = hamiltonian(spin_system, compute_aniso=True)
    H = Iso + orientation(Q, [1, 2, 3])
    C = carrier(spin_system, '14N')
    H = rotframe(spin_system, C, H, '14N', 2)

    # Get the control operators
    Lx = operator(spin_system, 'Lx', '14N')
    Ly = operator(spin_system, 'Ly', '14N')

    # Define control parameters
    control = {}
    control['isotopes'] = ['14N']
    control['channels'] = [1, 1]
    control['drifts'] = [[H]]
    control['operators'] = [Lx, Ly]

    # Starting and destination states
    control['rho_init'] = [rho_init]
    control['rho_targ'] = [rho_targ]

    # Pulse power and slice durations
    control['pwr_levels'] = 2 * np.pi * 50e3
    control['pulse_dt'] = 10e-8 * np.ones(100)

    # Optimisation method, amplitude profile and termination condition
    control['method'] = 'lbfgs'
    control['amplitudes'] = np.ones(100)
    control['max_iter'] = 100

    # Plotting options
    control['plotting'] = ['coherence_order', 'phi_controls']

    # Initial guess
    guess = np.random.randn(2, 100)

    # Spinach housekeeping
    spin_system = optimcon(spin_system, control)

    # Optimisation
    _, data = fmaxnewton(spin_system, grape_coop, guess)

    # Pull out final states
    outcome_a = data['traj_data'][0][0]['forward'][:, -1]
    outcome_b = data['traj_data'][1][0]['forward'][:, -1]

    # Print diagnostics
    print('   Outcome A          Outcome B          (A+B)/2            Target')
    oa = outcome_a.toarray() if hasattr(outcome_a, 'toarray') else np.asarray(outcome_a)
    ob = outcome_b.toarray() if hasattr(outcome_b, 'toarray') else np.asarray(outcome_b)
    rt = rho_targ.toarray() if hasattr(rho_targ, 'toarray') else np.asarray(rho_targ)
    print(np.column_stack([oa, ob, (oa + ob) / 2, rt]))


if __name__ == '__main__':
    state_transfer_coop()
