"""
A transfer of population from the lowermost energy level in a
four-spin system to the uppermost energy level using the wave-
function space version of the GRAPE algorithm.

Translated from state_transfer_wf.m

Calculation time: minutes.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    callum.musselwhite@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

from spintropy import (
    create,
    basis,
    operator,
    assume,
    hamiltonian,
    frqoffset,
    optimcon,
    fmaxnewton,
    grape_xy,
    shaped_pulse_xy,
    num2str,
)


def state_transfer_wf():
    """Wavefunction GRAPE for population transfer in a four-spin system."""

    # Magnetic field
    sys = {'magnet': 14.1}

    # Isotopes
    sys['isotopes'] = ['1H', '1H', '13C', '13C']

    # Interactions
    inter = {'zeeman': {'scalar': [1.5, 2.0, 30.0, 40.0]}}
    inter['coupling'] = {'scalar': [[None] * 4 for _ in range(4)]}
    inter['coupling']['scalar'][0][1] = 7.0
    inter['coupling']['scalar'][0][2] = 150
    inter['coupling']['scalar'][1][3] = 150
    inter['coupling']['scalar'][2][3] = 50

    # Basis set
    bas = {'formalism': 'zeeman-wavef', 'approximation': 'none'}

    # Run Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Bottom ground state to start
    rho_init = np.zeros((16, 1))
    rho_init[-1] = 1

    # Top excited state to finish
    rho_targ = np.zeros((16, 1))
    rho_targ[0] = 1

    # Get the control operators
    LxH = operator(spin_system, 'Lx', '1H')
    LyH = operator(spin_system, 'Ly', '1H')
    LxC = operator(spin_system, 'Lx', '13C')
    LyC = operator(spin_system, 'Ly', '13C')

    # Drift Hamiltonian
    H, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Transmitter offsets
    parameters = {'spins': ['1H', '13C'], 'offset': [1050, 5285]}
    H = frqoffset(spin_system, H, parameters)

    # Define control parameters
    control = {}
    control['isotopes'] = ['1H', '13C']
    control['channels'] = [1, 1, 2, 2]
    control['drifts'] = [[H]]
    control['operators'] = [LxH, LyH, LxC, LyC]

    # Starting and destination states
    control['rho_init'] = [rho_init]
    control['rho_targ'] = [rho_targ]

    # Pulse power and slice durations
    control['pwr_levels'] = 2 * np.pi * np.array([460, 480, 500, 520, 540])
    control['pulse_dt'] = 1.5e-4 * np.ones(100)

    # Penalties, optimisation method and termination condition
    control['penalties'] = ['NS', 'SNS']
    control['p_weights'] = [0.1, 10]
    control['method'] = 'goodwin'
    control['max_iter'] = 100

    # Plots during optimisation
    control['plotting'] = ['xy_controls', 'spectrogram']

    # Spinach housekeeping
    spin_system = optimcon(spin_system, control)

    # Initial guess
    guess = np.random.randn(4, 100) / 10

    # Run the optimisation, get normalised pulse
    pulse, _ = fmaxnewton(spin_system, grape_xy, guess)

    # Apply power level scaling
    pulse = np.mean(control['pwr_levels']) * pulse
    pulse = [pulse[k, :] for k in range(4)]

    # Run a test simulation using the optimal pulse
    print('running test simulation...')
    rho, _, _ = shaped_pulse_xy(spin_system, H, control['operators'], pulse, control['pulse_dt'], rho_init, 'expv-pwc')
    fidelity = np.real(rho_targ.conj().T @ rho).item()
    print(f'Re[<target|rho(T)>] = {num2str(fidelity)}')


if __name__ == '__main__':
    state_transfer_wf()
