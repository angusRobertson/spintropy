"""
Optimal control pulse optimisation for state-to-state transfer across a
scalar coupling in a hydrofluorocarbon fragment spin system. The starting
state is Z-magnetisation on 1H, the destination state is quadrature
transverse magnetisation on 19F.

A phase cycle is specified: a flip in the phase of the fluorine channel
must produce the corresponding flip in the phase of the resulting
magnetisation on 19F.

Translated from features_phase_cycle.m

Calculation time: minutes.

MATLAB implementation author(s):

    david.goodwin@inano.au.dk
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
    optimcon,
    fmaxnewton,
    grape_xy,
    shaped_pulse_xy,
    stateinfo,
)


def features_phase_cycle():
    """LBFGS-GRAPE with phase cycle for HCF transfer."""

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
    rho_targ = state(spin_system, ['L+'], [2]) + state(spin_system, ['L-'], [2])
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

    # Pulse powers (rad/s) and slice durations
    control['pwr_levels'] = 2 * np.pi * np.linspace(0.8e3, 1.2e3, 5)
    control['pulse_dt'] = 2e-4 * np.ones(50)

    # Penalty, optimisation method and termination condition
    control['penalties'] = ['SNS']
    control['p_weights'] = 100
    control['method'] = 'lbfgs'
    control['max_iter'] = 100

    # Phase cycle (only 0, pi supported so far)
    control['phase_cycle'] = np.array([[0, 0, 0, 0, 0], [0, 0, 0, np.pi, np.pi]])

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

    # Run test simulations
    for n in range(control['phase_cycle'].shape[0]):
        # Apply the phase to the pulse
        f_channel = pulse[4:6, :]
        phi = control['phase_cycle'][n, 3]
        rot = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
        f_channel = rot @ f_channel
        phased_pulse = pulse.copy()
        phased_pulse[4:6, :] = f_channel

        # Run a test simulation using the optimal pulse
        print(f'Test simulation, phase cycle step {n + 1}:')
        phased_pulse_list = [phased_pulse[k, :] for k in range(6)]
        rho, _, _ = shaped_pulse_xy(
            spin_system, H, control['operators'], phased_pulse_list, control['pulse_dt'], rho_init, 'expv-pwc'
        )

        # Run state diagnostics
        stateinfo(spin_system, rho, 10)


if __name__ == '__main__':
    features_phase_cycle()
