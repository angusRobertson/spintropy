"""
Tests the two-spin scalar-coupling Hamiltonian. Syntax:

    test_scalar_coupling_hamiltonian()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks that an isotropic scalar coupling J produces the textbook
Hamiltonian 2*pi*J*(Ix*Sx+Iy*Sy+Iz*Sz).

Translated from test_scalar_coupling_hamiltonian.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from spintropy import assume, hamiltonian, operator
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_scalar_coupling_hamiltonian():
    """an isotropic J coupling must produce 2*pi*J I dot S."""

    # Build a two-proton Hilbert-space spin system with a 10 Hz J coupling
    sys = {}
    sys['magnet'] = 0
    sys['isotopes'] = ['1H', '1H']
    inter: dict[str, Any] = {}
    inter['zeeman'] = {'scalar': [0, 0]}
    nspins = 2
    inter['coupling'] = {'scalar': [[None] * nspins for _ in range(nspins)]}
    inter['coupling']['scalar'][0][1] = 10
    inter['coupling']['scalar'][1][1] = 0
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Build Spinach and textbook Hamiltonians
    # DIV: 260c2e435570e874e5291e
    H_obs, _ = hamiltonian(assume(spin_system, 'nmr'))
    # DIV: dab79e0d6896875520153a
    IxSx = operator(spin_system, ['Lx', 'Lx'], [0, 1])
    IySy = operator(spin_system, ['Ly', 'Ly'], [0, 1])
    IzSz = operator(spin_system, ['Lz', 'Lz'], [0, 1])
    H_ref = 2 * np.pi * 10 * (IxSx + IySy + IzSz)

    # Check the scalar-coupling Hamiltonian
    test_close(
        'isotropic J Hamiltonian',
        H_obs,
        H_ref,
        1e-9,
        1e-12,
        'scalar coupling is rotationally invariant I dot S in rad/s units',
    )
