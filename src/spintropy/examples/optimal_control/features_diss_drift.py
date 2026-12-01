"""
Optimal control optimisation of a pulse performing magnetisation
transfer from H(N) to C(O) in a typical protein backbone spin
system (literature data for shifts and couplings) with a range
of pulse powers emulating B1 inhomogeneity and a range of offsets
to account for imperfect transmitter placement.

The dynamics includes dissipative terms in the drift generator:
C(O) and N(H) are set to have rapid transverse relaxation. Four-
spin correlation approximation is used, wherein five-spin and
higher correlations are dropped from the basis set.

The waveform is optimized with LBFGS-GRAPE algorithm with point-
by-point variation and a penalty on the waveform amplitude.

    http://dx.doi.org/10.1016/j.jmr.2011.07.023

Translated from features_diss_drift.m

Calculation time: hours.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    david.goodwin@inano.au.dk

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
    relaxation,
    frqoffset,
    optimcon,
    fmaxnewton,
    grape_xy,
    num2str,
    shaped_pulse_xy,
)


@add_citation('DeFouquieres2011', 'Second order GRAPE optimal control')
def features_diss_drift():
    """LBFGS-GRAPE with dissipative drift for protein backbone transfer."""

    # Magnetic field
    sys = {'magnet': 9.4}

    # Spin system
    sys['isotopes'] = ['15N', '1H', '13C', '13C', '13C', '15N']
    sys['labels'] = ['N_(n)', 'H', 'CA', 'CB', 'C', 'N_(n+1)']

    # Textbook chemical shifts, ppm
    inter = {'zeeman': {'scalar': [119.79, 8.03, 57.32, 27.71, 177.25, 115.55]}}

    # Scalar couplings, Hz (literature values)
    inter['coupling'] = {'scalar': [[None] * 6 for _ in range(6)]}
    inter['coupling']['scalar'][0][2] = -11
    inter['coupling']['scalar'][1][2] = 140
    inter['coupling']['scalar'][2][3] = 35
    inter['coupling']['scalar'][2][4] = 55
    inter['coupling']['scalar'][2][5] = 7
    inter['coupling']['scalar'][4][5] = -15

    # Relaxation theory
    inter['relaxation'] = ['t1_t2']
    inter['r1_rates'] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    inter['r2_rates'] = [50.0, 1.0, 1.0, 1.0, 100.0, 50.0]
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'diagonal'

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-0', 'inter_level': 4}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Set up and normalise the initial state
    rho_init = state(spin_system, ['Lz'], [1])
    rho_init = rho_init / spnorm(rho_init)

    # Set up and normalise the target state
    rho_targ = state(spin_system, ['Lz'], [4])
    rho_targ = rho_targ / spnorm(rho_targ)

    # Control operators
    LxH = operator(spin_system, 'Lx', '1H')
    LxC = operator(spin_system, 'Lx', '13C')
    LxN = operator(spin_system, 'Lx', '15N')
    LyH = operator(spin_system, 'Ly', '1H')
    LyC = operator(spin_system, 'Ly', '13C')
    LyN = operator(spin_system, 'Ly', '15N')

    # Offset operators
    LzH = operator(spin_system, 'Lz', '1H')
    LzC = operator(spin_system, 'Lz', '13C')
    LzN = operator(spin_system, 'Lz', '15N')

    # Dissipative drift Liouvillian
    spin_system = assume(spin_system, 'nmr')
    H, _ = hamiltonian(spin_system)
    L = H + 1j * relaxation(spin_system)

    # Put transmitters in the right place
    parameters = {'spins': ['1H', '13C', '15N'], 'offset': [3214, 10000, -4800]}
    L = frqoffset(spin_system, L, parameters)

    # Define control parameters
    control = {}
    control['isotopes'] = ['1H', '13C', '15N']
    control['channels'] = [1, 1, 2, 2, 3, 3]
    control['drifts'] = [[L]]
    control['operators'] = [LxH, LyH, LxC, LyC, LxN, LyN]

    # Offset operators and offset ranges (Hz)
    control['off_ops'] = [LzH, LzC, LzN]
    control['offsets'] = [
        np.linspace(-100, 100, 3),
        np.linspace(-100, 100, 3),
        np.linspace(-100, 100, 3),
    ]

    # Starting and destination states
    control['rho_init'] = [rho_init]
    control['rho_targ'] = [rho_targ]

    # Pulse power (rad/s) and slice durations
    control['pwr_levels'] = 2 * np.pi * np.linspace(0.9e3, 1.1e3, 5)
    control['pulse_dt'] = 4e-5 * np.ones(500)

    # Penalties, optimisation method and termination condition
    control['penalties'] = ['NS']
    control['p_weights'] = 0.01
    control['method'] = 'lbfgs'
    control['max_iter'] = 500

    # Control trajectory analysis plots
    control['plotting'] = ['correlation_order', 'local_each_spin', 'amp_controls', 'spectrogram']

    # Spinach housekeeping
    spin_system = optimcon(spin_system, control)

    # Start with pi/2 on 1H;
    # end with pi/2 on 13C
    guess = np.random.randn(6, 500) / 10
    guess[1, 0:20] = 0.25
    guess[3, -21:] = 0.25

    # Run the optimisation
    pulse, _ = fmaxnewton(spin_system, grape_xy, guess)

    # Apply power level scaling
    pulse = np.mean(control['pwr_levels']) * pulse
    pulse = [pulse[k, :] for k in range(6)]

    # Run a test simulation using the optimal pulse
    print('running test simulation...')
    rho, _, _ = shaped_pulse_xy(spin_system, L, control['operators'], pulse, control['pulse_dt'], rho_init, 'expv-pwc')
    fidelity = np.real(rho_targ.conj().T @ rho).item()
    print('Re[<target|rho(T)>] = ' + num2str(fidelity))


if __name__ == '__main__':
    features_diss_drift()
