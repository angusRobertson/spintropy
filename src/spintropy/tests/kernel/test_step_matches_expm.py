"""
Tests Hilbert-space propagation against matrix exponentiation. Syntax:

    test_step_matches_expm()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks the Spinach sign convention for density-matrix evolution:
rho(t)=exp(-iHt) rho(0) exp(+iHt).

Translated from test_step_matches_expm.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as sla

from spintropy import pauli, step
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_step_matches_expm():
    """step() must reproduce unitary density-matrix propagation."""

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

    # Define a Hamiltonian and an initial density matrix
    S = pauli(2)
    H = 2 * np.pi * 123 * S['z']
    rho = S['x'] + 0.25 * S['y']
    dt = 2.5e-3

    # Build the independent exact propagator
    # DIV: fa3a836571db76425397fe
    P = sla.expm((-1j * H * dt).toarray())
    rho_ref = P @ rho @ P.conj().T
    rho_obs = step(spin_system, H, rho, dt)

    # Check exact finite-dimensional propagation
    test_close(
        'step versus expm',
        rho_obs,
        rho_ref,
        1e-13,
        1e-13,
        'finite Hilbert-space propagation is exactly unitary',
    )
