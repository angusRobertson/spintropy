"""
A MAS DNP simulation performed as described in Fred Mentink-
Vigier's paper (Spinach rotation conventions are different):

        http://dx.doi.org/10.1016/j.jmr.2015.07.001

Steady state rotor period simulation for a single crystal,
computed using Newton-Raphson steady state solver.

Translated from cross_effect_mas_steady.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    assume,
    basis,
    create,
    equilibrium,
    hamiltonian,
    kfigure,
    num2str,
    operator,
    propagator,
    relaxation,
    rotor_stack,
    spinach_capture,
    state,
    steady,
    step,
    trajan,
)
from spintropy.kernel.backend import to_cpu


@add_citation('MentinkVigier2015', 'MAS-DNP cross effect theory')
def cross_effect_mas_steady():
    """Cross effect MAS DNP steady state simulation for a single crystal."""

    # Magnet field
    sys = {'magnet': 9.394, 'isotopes': ['E', 'E', '1H']}

    # Interactions
    inter = {
        'zeeman': {
            'eigs': [
                np.array([2.0094, 2.0060, 2.0017]),
                np.array([2.0094, 2.0060, 2.0017]),
                np.array([0.00, 0.00, 0.00]),
            ],
            'euler': [
                np.array([0.00, 0.00, 0.00]),
                np.pi * np.array([107, 108, 124]) / 180,
                np.array([0.00, 0.00, 0.00]),
            ],
        },
        'coupling': {},
    }

    # Coupling tensors (3x3 nested lists for 3 spins)
    n = 3
    coupling_eigs = [[None] * n for _ in range(n)]
    coupling_eigs[0][1] = np.array([23.0e6, -11.5e6, -11.5e6])
    coupling_eigs[0][2] = np.array([1.5e6, -0.75e6, -0.75e6])
    inter['coupling']['eigs'] = coupling_eigs

    coupling_euler = [[None] * n for _ in range(n)]
    coupling_euler[0][1] = np.pi * np.array([0.00, 135, 0.00]) / 180
    coupling_euler[0][2] = np.array([0.00, 0.00, 0.00])
    inter['coupling']['euler'] = coupling_euler

    # Relaxation parameters
    inter['relaxation'] = ['nottingham']
    inter['nott_r1e'] = 1 / 0.3e-3
    inter['nott_r1n'] = 1 / 4.0
    inter['nott_r2e'] = 1 / 1.0e-6
    inter['nott_r2n'] = 1 / 0.2e-3
    inter['temperature'] = 100
    inter['equilibrium'] = 'dibari'
    inter['rlx_keep'] = 'secular'

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Stack generation parameters
    parameters = {
        'axis': np.array([np.sqrt(2 / 3), 0, np.sqrt(1 / 3)]),
        'rframes': [],
        'orientation': np.pi * np.array([320, 141, 80]) / 180,
        'spins': ['E', '1H'],
        'masframe': 'magnet',
        'offset': [0, 0],
        'max_rank': 3000,
    }

    # Rotor stack generation
    H, _ = rotor_stack(spin_system, parameters, 'esr')

    # Microwave operator
    Hmw = operator(spin_system, 'Lx', 'E')

    # Zeeman offset operators
    HzE = operator(spin_system, 'Lz', 'E')

    # Experiment parameters
    parameters['mw_pwr'] = 0.85e6
    parameters['mw_off'] = -400e6
    parameters['rate'] = 12.5e3

    # Relaxation superoperator
    R = relaxation(spin_system)

    # Rotor period integration
    nsteps = len(H)
    P = sp.eye(H[0].shape[0], format='csc')
    spin_system['sys']['output'] = 'hush'
    for n in range(nsteps):
        P = (
            propagator(
                spin_system,
                H[n] + 2 * np.pi * parameters['mw_pwr'] * Hmw + 2 * np.pi * parameters['mw_off'] * HzE + 1j * R,
                1 / (nsteps * parameters['rate']),
            )
            @ P
        )

    # Steady state
    rho_st = steady(spin_system, P, None, 'newton')

    # Rotor period trajectory
    nsteps = len(H)
    rho = np.zeros((len(rho_st), nsteps), dtype=complex)
    rho[:, 0] = rho_st
    for n in range(1, nsteps):
        rho[:, n] = to_cpu(
            step(
                spin_system,
                H[n] + 2 * np.pi * parameters['mw_pwr'] * Hmw + 2 * np.pi * parameters['mw_off'] * HzE + 1j * R,
                rho[:, n - 1],
                1 / (nsteps * parameters['rate']),
            )
        )

    # Trajectory analysis
    kfigure()
    trajan(spin_system, rho, 'level_populations')
    plt.show()

    # Thermal equilibrium state
    H_lab, _ = hamiltonian(assume(spin_system, 'labframe'), 'left')
    rho_eq = equilibrium(spin_system, H_lab)

    # Enhancement factor
    coil = state(spin_system, 'Lz', '1H')
    Hz_dnp = np.mean(coil.conj().T @ rho)
    Hz_eq = coil.conj().T @ rho_eq
    enh_factor = np.real(Hz_dnp / Hz_eq)
    print('Enhancement factor: ' + num2str(np.asarray(enh_factor).reshape(-1)))

    spinach_capture(enh_factor=enh_factor)


if __name__ == '__main__':
    cross_effect_mas_steady()
