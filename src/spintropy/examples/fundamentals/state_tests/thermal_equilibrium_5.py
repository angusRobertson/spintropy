"""
Cross-formalism test of state recovery towards the
thermodynamic equilibrium.

Translated from thermal_equilibrium_5.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import (
    assume,
    basis,
    create,
    equilibrium,
    evolution,
    hamiltonian,
    operator,
    relaxation,
    spinach_capture,
    state,
    step,
)


def thermal_equilibrium_5():
    """Cross-formalism thermalisation method recovery test."""

    # Magnet field
    sys = {}
    sys['magnet'] = 9.4

    # Isotopes
    sys['isotopes'] = ['19F', '19F', '19F', '19F']

    # Chemical shifts
    inter = {}
    inter['zeeman'] = {'scalar': [-120.5380, -133.9429, -129.3169, -129.5320]}

    # J-couplings
    inter['coupling'] = {'scalar': [[None] * 4 for _ in range(4)]}
    inter['coupling']['scalar'][0][1] = 271.2924
    inter['coupling']['scalar'][2][3] = 271.2924
    inter['coupling']['scalar'][0][2] = 0.5401
    inter['coupling']['scalar'][0][3] = -25.9884
    inter['coupling']['scalar'][1][2] = 9.9625
    inter['coupling']['scalar'][1][3] = -40.7675

    # Relaxation theory parameters
    inter['relaxation'] = ['damp']
    inter['temperature'] = 40
    inter['damp_rate'] = 5.0
    inter['rlx_keep'] = 'labframe'

    # Formalisms and methods to test
    formalisms = ['sphten-liouv', 'zeeman-liouv']
    methods = ['dibari', 'IME']
    traj = [[None, None], [None, None]]

    # Loop over formalisms
    for n, formalism in enumerate(formalisms):
        # Loop over methods
        for k, method in enumerate(methods):
            # Thermalisation method
            inter['equilibrium'] = method

            # Basis set
            bas = {}
            bas['formalism'] = formalism
            bas['approximation'] = 'none'

            # Enable zero track elimination
            sys['enable'] = ['zte']

            # Spinach housekeeping
            spin_system = create(sys, inter)
            spin_system = basis(spin_system, bas)

            # Get thermal equilibrium state
            rho_eq = equilibrium(spin_system)

            # Flip the magnetisation over
            Fx = operator(spin_system, 'Lx', '19F')
            rho = step(spin_system, Fx, rho_eq, np.pi)

            # Get the evolution generator
            spin_system = assume(spin_system, 'nmr')
            H, _ = hamiltonian(spin_system)
            L = H + 1j * relaxation(spin_system)

            # Get recovery trajectories
            coil = state(spin_system, 'Lz', '19F')
            traj[n][k] = evolution(spin_system, L, coil, rho, 1e-3, 1000, 'observable')

    # Differences between formalisms and methods
    a = np.linalg.norm(traj[0][0] - traj[1][0], 2) / np.linalg.norm(traj[0][0] + traj[1][0], 2)
    b = np.linalg.norm(traj[0][1] - traj[1][1], 2) / np.linalg.norm(traj[0][1] + traj[1][1], 2)
    c = np.linalg.norm(traj[0][0] - traj[0][1], 2) / np.linalg.norm(traj[0][0] + traj[0][1], 2)
    d = np.linalg.norm(traj[1][0] - traj[1][1], 2) / np.linalg.norm(traj[1][0] + traj[1][1], 2)

    # Flatten the 2x2 grid of recovery curves column by column
    # DIV: 315880fdbffd2e9b7c72ef
    traj = [traj[0][0], traj[1][0], traj[0][1], traj[1][1]]

    # Report the test result
    if max(a, b, c, d) > 1e-3:
        raise RuntimeError('Thermalisation formalism-method cross-check FAILED.')
    else:
        print('Thermalisation formalism-method cross-check PASSED.')

    spinach_capture(traj_1=traj[0], traj_2=traj[1], traj_3=traj[2], traj_4=traj[3])


if __name__ == '__main__':
    thermal_equilibrium_5()
