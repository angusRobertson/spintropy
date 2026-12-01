"""
A MAS DNP simulation performed as described in Fred Mentink-
Vigier's paper (Spinach rotation conventions are different):

        http://dx.doi.org/10.1016/j.jmr.2015.07.001

Spin system trajectory analysis within the first rotor period
for a single crystal.

Translated from solid_effect_mas_dynam.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import (
    add_citation,
    assume,
    basis,
    create,
    equilibrium,
    hamiltonian,
    kfigure,
    operator,
    relaxation,
    rotor_stack,
    spinach_capture,
    step,
    trajan,
)
from spintropy.kernel.backend import to_cpu

import matplotlib.pyplot as plt


@add_citation('MentinkVigier2015', 'MAS-DNP cross effect theory')
def solid_effect_mas_dynam():
    """Solid effect MAS DNP trajectory analysis for a single crystal."""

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

    # Thermal equilibrium state
    H_lab, _ = hamiltonian(assume(spin_system, 'labframe'), 'left')
    rho_eq = equilibrium(spin_system, H_lab)

    # Rotor period trajectory
    nsteps = len(H)
    rho = np.zeros((len(rho_eq), nsteps), dtype=complex)
    rho[:, 0] = np.asarray(rho_eq).ravel()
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

    spinach_capture(R=R, rho=rho)


if __name__ == '__main__':
    solid_effect_mas_dynam()
