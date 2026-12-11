"""
Optimal control pulse starting with Lz and populating the Ly state
on 87Rb in a quadrupolar rubidium system under magic angle spinning.
A phase-modulated pulse is produced.

Translated from mas_powder_control.m

Calculation time: hours.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    m.carravetta@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from scipy.sparse.linalg import norm as spnorm
import scipy.sparse as sps

from spintropy import (
    basis,
    create,
    drifts,
    eeqq2nqi,
    fmaxnewton,
    grape_phase,
    num2str,
    operator,
    optimcon,
    parfor,
    singlerot,
    spinach_capture,
    state,
)
from spintropy.examples.optimal_control.drift_member_fidelity import drift_member_fidelity


def mas_powder_control():
    """Phase-modulated OC pulse for 87Rb under MAS."""

    # System specification
    sys = {'magnet': 9.413, 'isotopes': ['87Rb']}

    # Quadrupolar coupling
    inter = {'coupling': {'matrix': [[None]]}}
    inter['coupling']['matrix'][0][0] = eeqq2nqi(1.68e6, 0.2, 3 / 2, [0, 0, 0])

    # Basis set and formalism
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # MAS experiment parameters: spinning axis, spinning rate (Bruker direction), powder grid, spinner rank
    parameters = {}
    parameters['axis'] = [np.sqrt(2 / 3), 0, np.sqrt(1 / 3)]
    parameters['rate'] = -20e3
    parameters['grid'] = 'rep_2ang_100pts_sph'
    parameters['max_rank'] = 8

    # Spins involved, rotating frame order and diagnostic output
    parameters['spins'] = ['87Rb']
    parameters['rframes'] = [['87Rb', 3]]
    parameters['verbose'] = 0

    # Drift Liouvillians and classical subspace dimension for the ensemble
    control = {}
    control['drifts'], spc_dim = drifts(spin_system, singlerot, parameters, 'qnmr')

    # Initial state - Lz
    rho_init = state(spin_system, 'Lz', '87Rb')
    space_part = np.ones((spc_dim, 1))
    rho_init = sps.kron(space_part, rho_init)
    rho_init = rho_init / spnorm(rho_init)
    control['rho_init'] = [rho_init]

    # Target state - Ly
    rho_targ = state(spin_system, 'Ly', '87Rb')
    rho_targ = sps.kron(space_part, rho_targ)
    rho_targ = rho_targ / spnorm(rho_targ)
    control['rho_targ'] = [rho_targ]

    # Control operators
    Lx = operator(spin_system, 'Lx', '87Rb')
    Ly = operator(spin_system, 'Ly', '87Rb')
    space_part_eye = sps.eye(spc_dim)
    Lx = sps.kron(space_part_eye, Lx)
    Ly = sps.kron(space_part_eye, Ly)

    # Offset operator
    Lz = operator(spin_system, 'Lz', '87Rb')
    Lz = sps.kron(space_part_eye, Lz)

    # Control parameters
    control['isotopes'] = ['87Rb']
    control['channels'] = [1, 1]
    control['operators'] = [Lx, Ly]

    # Slice up one rotor period, power levels per channel
    control['pulse_dt'] = 0.5e-6 * np.ones(100)
    control['pwr_levels'] = 2 * np.pi * np.array([110, 120, 130]) * 1e3 / np.sqrt(2)

    # Offset distribution and offset operator
    control['offsets'] = [np.linspace(-1e3, +1e3, 5)]
    control['off_ops'] = [Lz]

    # Optimisation method, termination condition and amplitude profile
    control['method'] = 'lbfgs'
    control['max_iter'] = 100
    control['amplitudes'] = np.ones(100)

    # Plotting options
    control['plotting'] = ['phi_controls', 'robustness', 'xy_controls', 'spectrogram']

    # Initial guess
    guess = (np.pi / 2) * np.ones(100)

    # Spinach housekeeping
    spin_system = optimcon(spin_system, control)

    # Run the optimisation
    pulse, _ = fmaxnewton(spin_system, grape_phase, guess)

    # Construct Cartesian waveform
    pulse_x = np.mean(control['pwr_levels']) * np.cos(pulse)
    pulse_y = np.mean(control['pwr_levels']) * np.sin(pulse)

    # The spin system of the averaging loop, less the ensemble that optimcon() froze for the optimiser
    # DIV: 2136796084e231b421c5c6
    loop_system = dict(spin_system)
    loop_system['control'] = {
        name: field
        for name, field in spin_system['control'].items()
        if name not in ('catalog', 'worker_cases', 'invariants', 'drift_slices')
    }

    # Average over the systems
    fid = np.zeros(len(control['drifts']))
    # DIV: 2136796084e231b421c5c6
    fid[:] = parfor(
        drift_member_fidelity,
        control['drifts'],
        (loop_system, {key: control[key] for key in ('operators', 'pulse_dt')}, pulse_x, pulse_y, rho_init, rho_targ),
    )

    # Report fidelity
    print(f'Average fidelity {num2str(np.mean(fid))}')

    spinach_capture(fid=fid)


if __name__ == '__main__':
    mas_powder_control()
