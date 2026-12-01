"""
Tests zero-duration propagation. Syntax:

    test_step_zero_time()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks the identity limit of the propagator: a zero time step
must leave the density matrix exactly unchanged.

Translated from test_step_zero_time.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import pytest

from spintropy import pauli, step
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_step_zero_time():
    """a propagator over zero time is the identity map."""

    # Build a one-proton Hilbert-space spin system
    sys = {}
    sys['magnet'] = 0
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0]}
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Propagate an arbitrary Hermitian density matrix for zero time
    S = pauli(2)
    rho = S['x'] + 2 * S['z']
    H = 3 * S['x'] + 5 * S['z']
    rho_obs = step(spin_system, H, rho, 0)

    # Check the identity limit
    test_close(
        'rho(t=0)=rho(0)',
        rho_obs,
        rho,
        1e-15,
        1e-15,
        'zero-duration evolution cannot change the state',
    )
