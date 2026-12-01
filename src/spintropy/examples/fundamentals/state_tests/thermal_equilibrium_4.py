"""
Test of the invariance of the thermal equilibrium state under the
thermalised relaxation superoperator.

Translated from thermal_equilibrium_4.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from spintropy import assume, basis, create, equilibrium, hamiltonian, relaxation, spinach_capture, thermalize


def thermal_equilibrium_4():
    """Test R*rho_eq invariance under thermalised relaxation superoperator."""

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
    # Thermalised later
    inter['equilibrium'] = 'zero'
    inter['temperature'] = 40
    inter['damp_rate'] = 5.0
    inter['rlx_keep'] = 'labframe'

    # Formalisms to test
    formalisms = ['sphten-liouv', 'zeeman-liouv']

    # Loop over formalisms
    for formalism in formalisms:
        # Basis set
        bas = {}
        bas['formalism'] = formalism
        bas['approximation'] = 'none'

        # Spinach housekeeping
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Get thermal equilibrium state
        rho_eq = equilibrium(spin_system)

        # Get relaxation superoperator
        R = relaxation(spin_system)

        # Thermalise using Dibari-Levitt method
        HLSPS, _ = hamiltonian(assume(spin_system, 'labframe'), 'left')
        Rt = thermalize(spin_system, R, HLSPS, inter['temperature'], rho_eq, 'dibari')

        # Check the norm of the action
        action = Rt @ rho_eq
        nrm = np.linalg.norm(action.toarray() if sparse.issparse(action) else action, 2)
        if nrm > 1e-9:
            raise RuntimeError('R*rho_eq action test FAILED.')

        # Thermalise using inhomogeneous master equation
        Rt = thermalize(spin_system, R, None, None, rho_eq, 'IME')

        # Check the norm of the action
        action = Rt @ rho_eq
        nrm = np.linalg.norm(action.toarray() if sparse.issparse(action) else action, 2)
        if nrm > 1e-9:
            raise RuntimeError('R*rho_eq action test FAILED.')

    # Report good test result
    print('R*rho_eq action test PASSED.')

    spinach_capture(rho_eq=rho_eq, R=R, Rt=Rt)


if __name__ == '__main__':
    thermal_equilibrium_4()
