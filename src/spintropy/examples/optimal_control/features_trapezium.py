"""
Optimal control pulse optimisation for state-to-state transfer across a
scalar coupling in a hydrofluorocarbon fragment spin system. The starting
state is Z-magnetisation on 1H, the destination state is Z-magnetisation
on 19F. There are six control channels.

The waveform is treated as piecewise-linear using derivatives of a Lie
group product quadrature, as described in:

              https://doi.org/10.1016/j.jmr.2023.107478

Translated from features_trapezium.m

Calculation time: minutes.

MATLAB implementation author(s):

    u.rasulov@soton.ac.uk
    anupama.acharya@soton.ac.uk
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
    step,
    optimcon,
    fmaxnewton,
    grape_xy,
    num2str,
)
from spintropy.kernel.backend import is_gpu, to_cpu, to_gpu


@add_citation('Rasulov2023', 'Shaped pulses beyond piecewise-constant')
def features_trapezium():
    """Piecewise-linear GRAPE for HCF state transfer."""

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

    # Pulse powers (rad/s) and slice durations
    control['pwr_levels'] = 2 * np.pi * np.linspace(0.8e3, 1.2e3, 5)
    control['pulse_dt'] = 2e-4 * np.ones(50)

    # Penalty, piecewise-linear integrator, optimisation method and termination condition
    control['penalties'] = ['SNS']
    control['p_weights'] = 100
    control['integrator'] = 'trapezium'
    control['method'] = 'lbfgs'
    control['max_iter'] = 100

    # Plots during optimisation
    control['plotting'] = ['correlation_order', 'local_each_spin', 'xy_controls', 'spectrogram']

    # Spinach housekeeping
    spin_system = optimcon(spin_system, control)

    # Initial guess (51 knot points for 50 intervals)
    guess = np.random.randn(6, 51) / 3

    # Run the optimal control procedure
    pulse, _ = fmaxnewton(spin_system, grape_xy, guess)

    # Denormalise the waveform
    pulse = pulse * np.mean(control['pwr_levels'])

    # Run a test simulation using the optimal pulse
    print('running test simulation...')
    rho = rho_init.copy()
    for n in range(len(control['pulse_dt'])):
        # Build generators
        G_L = H.copy()
        G_R = H.copy()
        for k in range(pulse.shape[0]):
            G_L = G_L + pulse[k, n] * control['operators'][k]
            G_R = G_R + pulse[k, n + 1] * control['operators'][k]

        # Take the step using the piecewise-linear pulse model
        rho = step(spin_system, [G_L, (G_L + G_R) / 2, G_R], rho, control['pulse_dt'][n])

    # Report the fidelity, the overlap computed where the state is
    # DIV: 7de483ef4a0952157bbd2d
    target = to_gpu(rho_targ) if is_gpu(rho) else rho_targ
    fidelity = np.real(to_cpu(target.conj().T @ rho)).item()
    print(f'Re[<target|rho(T)>] = {num2str(fidelity)}')


if __name__ == '__main__':
    features_trapezium()
