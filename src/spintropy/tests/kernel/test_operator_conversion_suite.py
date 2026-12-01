"""
Tests Hilbert-to-Liouville operator conversion utilities. Syntax:

    test_operator_conversion_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks direct vectorisation identities for left, right,
commutation, and anticommutation superoperators, unit_oper dimensions,
and Lindbladian rate calibration.

Translated from test_operator_conversion_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import hilb2liouv, lindbladian, pauli, unit_oper
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_operator_conversion_suite():
    """operator conversion functions must implement vectorised product identities."""

    # Define a non-trivial Hermitian operator
    S = pauli(2)
    H = S['z'] + 0.2 * S['x']
    unit = sps.eye(2, format='csc')

    # Check direct vectorisation formulas
    test_close(
        'hilb2liouv left',
        hilb2liouv(H, 'left'),
        sps.kron(unit, H),
        1e-15,
        1e-15,
        'left multiplication vectorises as kron(I,H)',
    )
    test_close(
        'hilb2liouv right',
        hilb2liouv(H, 'right'),
        sps.kron(H.T, unit),
        1e-15,
        1e-15,
        'right multiplication vectorises as kron(transpose(H),I)',
    )
    test_close(
        'hilb2liouv comm',
        hilb2liouv(H, 'comm'),
        sps.kron(unit, H) - sps.kron(H.T, unit),
        1e-15,
        1e-15,
        'a commutator is left multiplication minus right multiplication',
    )
    test_close(
        'hilb2liouv acomm',
        hilb2liouv(H, 'acomm'),
        sps.kron(unit, H) + sps.kron(H.T, unit),
        1e-15,
        1e-15,
        'an anticommutator is left multiplication plus right multiplication',
    )
    test_close(
        'hilb2liouv statevec',
        hilb2liouv(H, 'statevec'),
        H.toarray().ravel(order='F'),
        1e-15,
        1e-15,
        'state-vector conversion stacks matrix columns',
    )

    # Check unit operator dimensions in major formalisms
    sys = {}
    sys['magnet'] = 0
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0]}
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)
    test_close(
        'zeeman-hilb unit_oper',
        unit_oper(spin_system),
        sps.eye(2, format='csc'),
        1e-15,
        1e-15,
        'Hilbert-space unit dimension is the spin multiplicity product',
    )
    bas['formalism'] = 'zeeman-liouv'
    spin_system = test_spin_system(sys, inter, bas)
    test_close(
        'zeeman-liouv unit_oper',
        unit_oper(spin_system),
        sps.eye(4, format='csc'),
        1e-15,
        1e-15,
        'Zeeman Liouville unit dimension is the square of Hilbert dimension',
    )

    # Check Lindbladian calibration on a simple vector
    A_left = np.diag([1, 0])
    A_right = np.diag([0, 1])
    rho = np.array([1, 1])
    rate = 3.5
    R = lindbladian(A_left, A_right, rho, rate)
    obs = np.real((rho.conj().T @ R @ rho) / (rho.conj().T @ rho))
    test_close(
        'lindbladian rate calibration',
        obs,
        -rate,
        1e-12,
        1e-12,
        'lindbladian() rescales the generator to the requested experimental decay rate',
    )
