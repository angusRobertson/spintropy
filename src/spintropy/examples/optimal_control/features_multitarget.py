"""
An example of multi-target optimal control pulse design in the context
of singlet state NMR spectroscopy. A pulse is designed that moves TT
(carbon-triplet, proton-triplet) into SS (carbon-singlet, proton-singlet)
and TS (carbon-triplet, proton-singlet) into ST (carbon-singlet, proton-
triplet) simultaneously. The system is assumed to have a distribution in
one of the J-couplings.

Translated from features_multitarget.m

Calculation time: hours.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    david.goodwin@inano.au.dk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from scipy.sparse.linalg import norm as spnorm
import scipy.sparse as sps

from spintropy import (
    create,
    basis,
    unit_state,
    operator,
    unit_oper,
    assume,
    hamiltonian,
    optimcon,
    fmaxnewton,
    grape_xy,
    shaped_pulse_xy,
    num2str,
)


def features_multitarget():
    """Multi-target GRAPE for singlet state NMR spectroscopy."""

    # Magnetic field
    sys = {'magnet': 14.1}

    # Isotopes
    sys['isotopes'] = ['1H', '13C', '13C', '1H']

    # Interactions
    inter = {'zeeman': {'scalar': [0.0, 0.0, 0.0, 0.0]}}
    inter['coupling'] = {'scalar': [[None] * 4 for _ in range(4)]}
    inter['coupling']['scalar'][0][1] = 15.0
    inter['coupling']['scalar'][2][3] = 15.0
    inter['coupling']['scalar'][0][2] = 3.0
    inter['coupling']['scalar'][1][3] = 3.0
    inter['coupling']['scalar'][1][2] = 150
    inter['coupling']['scalar'][0][3] = 8.0

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Run Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Set up relevant operators
    unit_left = unit_oper(spin_system)
    HxHx_left = operator(spin_system, ['Lx', 'Lx'], [0, 3], 'left')
    HyHy_left = operator(spin_system, ['Ly', 'Ly'], [0, 3], 'left')
    HzHz_left = operator(spin_system, ['Lz', 'Lz'], [0, 3], 'left')
    CxCx_left = operator(spin_system, ['Lx', 'Lx'], [1, 2], 'left')
    CyCy_left = operator(spin_system, ['Ly', 'Ly'], [1, 2], 'left')
    CzCz_left = operator(spin_system, ['Lz', 'Lz'], [1, 2], 'left')
    HS_left = unit_left / 4 - (HzHz_left + HyHy_left + HxHx_left)
    CS_left = unit_left / 4 - (CzCz_left + CyCy_left + CxCx_left)
    HT_left = unit_left / 4 - (HzHz_left - HyHy_left - HxHx_left)
    CT_left = unit_left / 4 - (CzCz_left - CyCy_left - CxCx_left)

    # Set up source and target states
    TT = CT_left @ HT_left @ unit_state(spin_system)
    TT = TT / spnorm(TT)
    TS = CT_left @ HS_left @ unit_state(spin_system)
    TS = TS / spnorm(TS)
    ST = CS_left @ HT_left @ unit_state(spin_system)
    ST = ST / spnorm(ST)
    SS = CS_left @ HS_left @ unit_state(spin_system)
    SS = SS / spnorm(SS)
    sources = [TT, TS]
    targets = [SS, ST]

    # Get the control operators
    LxH = operator(spin_system, 'Lx', '1H')
    LyH = operator(spin_system, 'Ly', '1H')
    LxC = operator(spin_system, 'Lx', '13C')
    LyC = operator(spin_system, 'Ly', '13C')

    # Generate a distribution in J-couplings
    J = np.linspace(13, 16, 11)
    H_list = []
    for m in range(len(J)):
        spin_system['inter']['coupling']['matrix'][0][1] = 2 * np.pi * J[m] * np.eye(3)
        H_m, _ = hamiltonian(assume(spin_system, 'nmr'))
        H_list.append([H_m])

    # Define control parameters
    control = {}
    control['isotopes'] = ['1H', '13C']
    control['channels'] = [1, 1, 2, 2]
    control['drifts'] = H_list
    control['operators'] = [LxH, LyH, LxC, LyC]

    # Initial and destination states
    control['rho_init'] = sources
    control['rho_targ'] = targets

    # Power level and interval grid
    control['pwr_levels'] = 2 * np.pi * 500
    control['pulse_dt'] = 5e-4 * np.ones(275)

    # Penalty, optimisation method and termination condition
    control['penalties'] = ['SNS']
    control['p_weights'] = 100
    control['method'] = 'lbfgs'
    control['max_iter'] = 150

    # Control trajectory analysis plots
    control['plotting'] = ['correlation_order', 'local_each_spin', 'xy_controls', 'robustness', 'spectrogram']

    # Make control system structure
    spin_system = optimcon(spin_system, control)

    # Run the optimisation from a random guess
    pulse, _ = fmaxnewton(spin_system, grape_xy, np.random.randn(4, 275) / 3)

    # Denormalise and format the waveform
    pulse = pulse * control['pwr_levels']
    pulse = [pulse[k, :] for k in range(4)]

    # Run a test simulation using the optimal pulse
    print('running test simulation...')
    rho_init_mat = sps.hstack(control['rho_init'])
    rho, _, _ = shaped_pulse_xy(
        spin_system, H_list[5][0], control['operators'], pulse, control['pulse_dt'], rho_init_mat, 'expv-pwc'
    )
    fidelity_a = np.real(control['rho_targ'][0].conj().T @ rho[:, 0]).item()
    fidelity_b = np.real(control['rho_targ'][1].conj().T @ rho[:, 1]).item()
    print('TT->SS: Re[<target|rho(T)>] = ' + num2str(fidelity_a))
    print('TS->ST: Re[<target|rho(T)>] = ' + num2str(fidelity_b))


if __name__ == '__main__':
    features_multitarget()
