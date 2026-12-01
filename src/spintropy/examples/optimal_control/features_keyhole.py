"""
Optimal control pulse optimisation for state-to-state transfer across a
scalar coupling in a hydrofluorocarbon fragment spin system. The starting
state is Z-magnetisation on 1H, the destination state is Z-magnetisation
on 19F. There are six control channels and a distribution over control
powers.

A keyhole condition is specified: the system must be in a two-spin order
at point 20 in the pulse time grid. LBFGS quasi-Newton optimiser is used
with a piecewise-linear control sequence.

Translated from features_keyhole.m

Calculation time: minutes.

MATLAB implementation author(s):

    david.goodwin@inano.au.dk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from functools import partial

import numpy as np
from scipy.sparse.linalg import norm as spnorm

from spintropy import (
    create,
    basis,
    state,
    operator,
    assume,
    hamiltonian,
    correlation,
    optimcon,
    fmaxnewton,
    grape_xy,
    shaped_pulse_xy,
    num2str,
)


def features_keyhole():
    """LBFGS-GRAPE with keyhole condition for HCF transfer."""

    # Magnetic field
    sys = {'magnet': 9.4}

    # Spin system
    sys['isotopes'] = ['1H', '13C', '19F']

    # Chemical shifts, ppm
    inter = {'zeeman': {'scalar': [0.0, 0.0, 0.0]}}

    # Scalar couplings, Hz (literature values)
    inter['coupling'] = {'scalar': [[None] * 3 for _ in range(3)]}
    inter['coupling']['scalar'][0][1] = 140
    inter['coupling']['scalar'][1][2] = -160

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Set up and normalise the initial state
    rho_init = state(spin_system, ['Lz'], [0])
    rho_init = rho_init / spnorm(rho_init)

    # Set up and normalise the target state
    rho_targ = state(spin_system, ['Lz'], [2])
    rho_targ = rho_targ / spnorm(rho_targ)

    # Control operators
    LxH = operator(spin_system, 'Lx', '1H')
    LyH = operator(spin_system, 'Ly', '1H')
    LxC = operator(spin_system, 'Lx', '13C')
    LyC = operator(spin_system, 'Ly', '13C')
    LxF = operator(spin_system, 'Lx', '19F')
    LyF = operator(spin_system, 'Ly', '19F')

    # Drift Hamiltonian
    H, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Define control parameters
    control = {}
    control['isotopes'] = ['1H', '13C', '19F']
    control['channels'] = [1, 1, 2, 2, 3, 3]
    control['drifts'] = [[H]]
    control['operators'] = [LxH, LyH, LxC, LyC, LxF, LyF]

    # Starting and destination states
    control['rho_init'] = [rho_init]
    control['rho_targ'] = [rho_targ]

    # Pulse powers (rad/s) and interval durations
    control['pwr_levels'] = 2 * np.pi * np.linspace(0.8e3, 1.2e3, 5)
    control['pulse_dt'] = 2e-4 * np.ones(50)

    # Penalty, optimisation method and termination condition
    control['penalties'] = ['SNS']
    control['p_weights'] = 100
    control['method'] = 'lbfgs'
    control['max_iter'] = 200

    # Set the keyhole
    control['keyholes'] = [None] * 50
    control['keyholes'][19] = partial(correlation, spin_system, orders=[2], spins='all')

    # Plots during optimisation
    control['plotting'] = ['correlation_order', 'local_each_spin', 'xy_controls', 'spectrogram']

    # Spinach housekeeping
    spin_system = optimcon(spin_system, control)

    # Initial guess
    guess = np.random.randn(6, 50) / 3

    # Run the optimal control procedure
    pulse, _ = fmaxnewton(spin_system, grape_xy, guess)

    # Denormalise and format the waveform
    pulse = pulse * np.mean(control['pwr_levels'])
    pulse = [pulse[k, :] for k in range(6)]

    # Run a test simulation using the optimal pulse
    print('running test simulation...')
    rho, _, _ = shaped_pulse_xy(spin_system, H, control['operators'], pulse, control['pulse_dt'], rho_init, 'expv-pwc')
    fidelity = np.real(rho_targ.conj().T @ rho).item()
    print(f'Re[<target|rho(T)>] = {num2str(fidelity)}')


if __name__ == '__main__':
    features_keyhole()
