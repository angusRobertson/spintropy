"""
Tests static powder and crystal contexts at one orientation. Syntax:

    test_ctx_powder_crystal()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test uses the single_crystal grid so that powder() and crystal()
represent the same Euler orientation of the same anisotropic one-spin
Hamiltonian.

Translated from test_ctx_powder_crystal.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import pytest

from spintropy import acquire, crystal, powder, state
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_ctx_powder_crystal():
    """powder() with the single_crystal grid must match crystal()."""

    # Build a one-spin anisotropic Liouville-space system
    sys = {}
    sys['magnet'] = 14.1
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'eigs': [[-2, -2, 4]], 'euler': [[0, 0, 0]]}
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    bas['projections'] = [+1]
    spin_system = test_spin_system(sys, inter, bas)

    # Set up a short static acquisition
    parameters: dict[str, Any] = {}
    parameters['spins'] = ['1H']
    parameters['rho0'] = state(spin_system, 'L+', '1H')
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['decouple'] = []
    parameters['offset'] = 0
    parameters['sweep'] = 2000
    parameters['npoints'] = 4
    parameters['grid'] = 'single_crystal'
    # DIV: dadc5f851139804dc21b07
    parameters['orientation'] = [0, 0, 0]
    parameters['serial'] = True
    parameters['verbose'] = 0

    # Run both production static contexts
    # DIV: f2ddefb8cf2f0dd4ee9136
    fid_powder = powder(spin_system, acquire, parameters, 'nmr')
    fid_crystal = crystal(spin_system, acquire, parameters, 'nmr')

    # Check that one-point powder averaging is a crystal calculation
    test_close(
        'single orientation powder',
        fid_powder,
        fid_crystal,
        1e-12,
        1e-12,
        'the single_crystal powder grid has unit weight at zero Euler angles',
    )
