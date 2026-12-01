"""
Tests the one-spin Zeeman Hamiltonian. Syntax:

    test_zeeman_hamiltonian()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks Spinach's NMR convention for a positive chemical shift:
the rotating-frame Hamiltonian contribution is -2*pi*nu*Lz.

Translated from test_zeeman_hamiltonian.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import assume, hamiltonian, operator, ppm2hz
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_zeeman_hamiltonian():
    """a scalar chemical shift must enter the NMR Hamiltonian with Spinach sign and rad/s units."""

    # Build a one-proton Hilbert-space spin system with a 1 ppm shift
    sys = {}
    sys['magnet'] = 14.1
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'scalar': [1]}
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Build Spinach and reference Hamiltonians
    # DIV: 1e50a595c7ab4c63f6075e
    H_obs, _ = hamiltonian(assume(spin_system, 'nmr'))
    nu = ppm2hz(1, sys['magnet'], '1H')
    # DIV: d5a7896d17a7f52deb9b53
    H_ref = -2 * np.pi * nu * operator(spin_system, 'Lz', 0)

    # Check the physical frequency and sign convention
    test_close(
        'one-spin Zeeman Hamiltonian',
        H_obs,
        H_ref,
        1e-6,
        1e-12,
        'positive ppm gives -omega*Lz in the Spinach NMR rotating-frame convention',
    )
