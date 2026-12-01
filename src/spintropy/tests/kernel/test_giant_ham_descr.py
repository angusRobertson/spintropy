"""
Tests the giant spin Hamiltonian descriptor route. Syntax:

    test_giant_ham_descr()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks that high-rank giant spin Hamiltonian terms assembled
through the descriptor route match direct spherical-tensor assembly.

Translated from test_giant_ham_descr.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import assume, hamiltonian, mprealloc, operator, orientation, wigner, num2str
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_giant_ham_descr():
    """high-rank giant spin terms must match direct spherical-tensor assembly."""

    # Check complete giant spin terms
    local_case('labframe', 'strong', np.array([0.41, 0.29, 0.13]))

    # Check secular giant spin terms
    local_case('deer-zz', 'secular', np.array([0.17, 0.39, 0.51]))


def local_case(assumption: str, strength: str, euler_angles: np.ndarray) -> None:
    """Checks one giant spin Hamiltonian assumption."""

    # Build a compact high-rank giant spin system
    sys = {}
    sys['magnet'] = 0
    sys['isotopes'] = ['E8']
    inter: dict[str, Any] = {}
    inter['zeeman'] = {'scalar': [0]}
    # fmt: off
    inter['giant'] = {'coeff': [[np.array([0.07e6, -0.01e6, 0.03e6]),
                                 np.array([0.02e6, 0.01e6, -0.03e6, 0.04e6, -0.02e6]),
                                 np.array([0.05e6, -0.02e6, 0.03e6, 0.04e6, -0.01e6, 0.02e6, -0.03e6])]],
                      'euler': [[np.array([0.11, 0.13, 0.17]),
                                 np.array([0.19, 0.23, 0.29]),
                                 np.array([0.31, 0.37, 0.41])]]}
    # fmt: on
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Apply the requested Hamiltonian assumption
    spin_system = assume(spin_system, assumption)

    # Build the production Hamiltonian
    I, Q = hamiltonian(spin_system, compute_aniso=True)
    H_obs = I + orientation(Q, euler_angles)

    # Build the direct reference Hamiltonian
    H_ref = local_ref(spin_system, euler_angles)

    # Check that high-rank components are present
    test_close(
        'giant spin rank depth ' + strength,
        float(len(Q) >= 3),
        1,
        0,
        0,
        'rank-three giant spin terms must extend the rotational basis',
    )

    # Check the oriented Hamiltonian
    test_close(
        'giant spin Hamiltonian ' + strength,
        H_obs,
        H_ref,
        1e-7,
        1e-12,
        'descriptor assembly must match direct spherical-tensor assembly',
    )


def local_ref(spin_system: dict, euler_angles: np.ndarray) -> sps.spmatrix:
    """Builds a direct spherical-tensor giant spin Hamiltonian reference."""

    # Start from a zero Hamiltonian
    H_ref = mprealloc(spin_system, 0)

    # Loop over spins
    for n in range(spin_system['comp']['nspins']):
        # Loop over spherical ranks
        for r in range(1, len(spin_system['inter']['giant']['coeff'][n]) + 1):
            # Compute the Wigner matrix
            W = wigner(r, euler_angles[0], euler_angles[1], euler_angles[2])

            # Process the giant spin assumption
            if spin_system['inter']['giant']['strength'][n] == 'strong':
                # Loop over spherical tensor projections
                for k in range(2 * r + 1):
                    # Contract coefficient components
                    coeff = W[k, :] @ spin_system['inter']['giant']['coeff'][n][r - 1]

                    # Add the operator contribution
                    if abs(coeff) > spin_system['tols']['liouv_zero']:
                        ist_spec = 'T' + num2str(r) + ',' + num2str(r - k)
                        H_ref = H_ref + coeff * operator(spin_system, [ist_spec], [n])

            elif spin_system['inter']['giant']['strength'][n] == 'secular':
                # Contract coefficient components
                coeff = W[r, :] @ spin_system['inter']['giant']['coeff'][n][r - 1]

                # Add the operator contribution
                if abs(coeff) > spin_system['tols']['liouv_zero']:
                    ist_spec = 'T' + num2str(r) + ',0'
                    H_ref = H_ref + coeff * operator(spin_system, [ist_spec], [n])

            elif spin_system['inter']['giant']['strength'][n] == 'ignore':
                # Move to the next term
                continue

    # Match the Hermitisation in orientation()
    H_ref = (H_ref + H_ref.conj().T) / 2

    return H_ref
