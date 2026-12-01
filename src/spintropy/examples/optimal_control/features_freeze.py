"""
Optimal control pulse optimisation for state-to-state transfer across a
scalar coupling in a hydrofluorocarbon fragment spin system. The starting
state is Z-magnetisation on 1H, the destination state is Z-magnetisation
on 19F. There are six control channels.

A freeze condition is specified - there are two periods in the control
sequence that the optimisation is not allowed to touch.

The waveform is optimised with the Newton-Raphson GRAPE algorithm
described in
                 http://dx.doi.org/10.1063/1.4949534

with point-by-point variation and a penalty on the waveform exceeding
a user-specified power threshold. The initial guess is a random pulse;
the optimisation typically achieves a fidelity of 0.999999.

Translated from features_freeze.m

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
    add_citation,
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
    num2str,
)


@add_citation('Goodwin2016', 'Newton-Raphson GRAPE optimal control')
def features_freeze():
    """Newton-Raphson GRAPE with freeze conditions for HCF transfer."""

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

    # Offset operator
    LzH = operator(spin_system, 'Lz', '1H')

    # Drift Hamiltonian
    H, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Define control parameters
    control = {}
    control['isotopes'] = ['1H', '13C', '19F']
    control['channels'] = [1, 1, 2, 2, 3, 3]
    control['drifts'] = [[H]]
    control['operators'] = [LxH, LyH, LxC, LyC, LxF, LyF]

    # Offset operator and offset range (Hz)
    control['off_ops'] = [LzH]
    control['offsets'] = [np.linspace(-1e3, +1e3, 5)]

    # Starting and destination states
    control['rho_init'] = [rho_init]
    control['rho_targ'] = [rho_targ]

    # Pulse powers (rad/s) and slice durations
    control['pwr_levels'] = 2 * np.pi * np.array([0.8, 0.9, 1.0]) * 1e3
    control['pulse_dt'] = 1e-4 * np.ones(100)

    # Penalty, optimisation method and termination condition
    control['penalties'] = ['NS']
    control['p_weights'] = 0.01
    control['method'] = 'goodwin'
    control['max_iter'] = 100

    # Initial guess
    guess = np.random.randn(6, 100) / 10
    # Frozen at 100 Hz
    guess[:, 29:40] = 0.1
    guess[:, 69:80] = 0.1

    # Freeze region
    control['freeze'] = np.zeros((6, 100), dtype=bool)
    # Frozen at 100 Hz
    control['freeze'][:, 29:40] = True
    control['freeze'][:, 69:80] = True

    # Plots during optimisation
    control['plotting'] = ['correlation_order', 'local_each_spin', 'xy_controls', 'spectrogram']

    # Spinach housekeeping
    spin_system = optimcon(spin_system, control)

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
    features_freeze()
