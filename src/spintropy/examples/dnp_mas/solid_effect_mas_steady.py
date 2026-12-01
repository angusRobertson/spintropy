"""
A MAS DNP simulation performed as described in Fred Mentink-
Vigier's paper (Spinach rotation conventions are different):

        http://dx.doi.org/10.1016/j.jmr.2015.07.001

Steady state rotor period simulation for a single crystal,
computed using Newton-Raphson steady state solver.

Translated from solid_effect_mas_steady.m

Calculation time: seconds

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
def solid_effect_mas_steady():
    """Solid effect MAS DNP steady state simulation for a single crystal."""

    # Magnet field
    sys = {'magnet': 9.403, 'isotopes': ['E', '1H']}

    # Interactions
    inter = {
        'zeeman': {
            'eigs': [np.array([2.00614, 2.00194, 2.00988]), np.array([0.00, 0.00, 0.00])],
            'euler': [np.pi * np.array([253.6, 105.1, 123.8]) / 180, np.array([0.00, 0.00, 0.00])],
        },
        'coordinates': [np.array([0.00, 0.00, 0.00]), np.array([0.00, 0.00, 3.00])],
    }

    # Relaxation parameters
    inter['relaxation'] = ['weizmann']
    inter['weiz_r1e'] = 1 / 0.3e-3
    inter['weiz_r1n'] = 1 / 4.0
    inter['weiz_r2e'] = 1 / 1.0e-6
    inter['weiz_r2n'] = 1 / 0.2e-3
    inter['weiz_r1d'] = np.zeros((2, 2))
    inter['weiz_r2d'] = np.zeros((2, 2))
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
        'orientation': np.array([0, 0, 0]),
        'spins': ['E', '1H'],
        'masframe': 'magnet',
        'offset': [0, 0],
        'max_rank': 3000,
    }

    # Rotor stack generation
    H, _ = rotor_stack(spin_system, parameters, 'esr')

    # Microwave operator
    Hmw = operator(spin_system, 'Lx', 'E')

    # Zeeman offset operator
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
    print(f'Enhancement factor: {enh_factor}')

    spinach_capture(enh_factor=enh_factor)


if __name__ == '__main__':
    solid_effect_mas_steady()
