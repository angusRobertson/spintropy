"""
Tests orientation() and average() on small exact cases. Syntax:

    test_orientation_average_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks the zero-Euler-angle orientation contraction against an
explicit diagonal Wigner sum and verifies that first-order average
Hamiltonian theory leaves an unmodulated Hamiltonian unchanged.

Translated from test_orientation_average_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import average, orientation
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_orientation_average_suite():
    """rotational helper kernels must preserve exact limiting cases."""

    # Build a synthetic rank-one rotational basis
    Q = [[[sps.csc_matrix((2, 2)) for _ in range(3)] for _ in range(3)]]
    Q[0][0][0] = sps.csc_matrix(np.array([[1.0, 0.0], [0.0, 0.0]]))
    Q[0][1][1] = sps.csc_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
    Q[0][2][2] = sps.csc_matrix(np.array([[0.0, 0.0], [0.0, 2.0]]))

    # Contract the zero-orientation Hamiltonian
    # DIV: 0d2454bf70fd5284c06cdd
    H = orientation(Q, np.array([0.0, 0.0, 0.0]))
    H_ref = Q[0][0][0] + Q[0][1][1] + Q[0][2][2]

    # Check the zero-angle Wigner identity path
    test_close(
        'zero Euler orientation',
        H,
        H_ref,
        1e-14,
        1e-14,
        'wigner(r,0,0,0) is the identity, so only diagonal rotational components remain',
    )

    # Build a quiet spin system for average() diagnostics
    sys = {}
    sys['magnet'] = 0
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0]}
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Define an unmodulated Hamiltonian decomposition
    # DIV: 4e4dfb29783773c22e2b6b
    Hp = sps.csc_matrix((2, 2))
    H0 = sps.csc_matrix(np.array([[0.0, 1.0], [-1.0, 0.0]]))
    Hm = sps.csc_matrix((2, 2))
    omega = 2 * np.pi * 1000

    # Run the production average Hamiltonian helper
    H_avg = average(spin_system, Hp, H0, Hm, omega, 'ah_first_order')

    # Check the exact unmodulated limit
    test_close(
        'unmodulated average',
        H_avg,
        H0,
        1e-14,
        1e-14,
        'with zero positive and negative Fourier components first-order averaging returns H0',
    )
