"""
Tests the liquid context against the direct acquire path. Syntax:

    test_ctx_liquid_acquire()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test runs a one-spin offset FID through liquid() and compares it
with the same Hamiltonian, relaxation, and kinetics objects passed
directly to acquire().

Translated from test_ctx_liquid_acquire.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import pytest

from spintropy import acquire, assume, frqoffset, hamiltonian, kinetics, liquid, relaxation, state
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_ctx_liquid_acquire():
    """liquid() must pass the offset Liouvillian to acquire()."""

    # Build a one-spin Liouville-space system
    sys = {}
    sys['magnet'] = 14.1
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0]}
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    bas['projections'] = [+1]
    spin_system = test_spin_system(sys, inter, bas)

    # Set up a short offset acquisition
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['rho0'] = state(spin_system, 'L+', '1H')
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['decouple'] = []
    parameters['offset'] = 25
    parameters['sweep'] = 1000
    parameters['npoints'] = 4
    parameters['needs'] = []
    parameters['rframes'] = []

    # Run the production liquid context
    fid_ctx = liquid(spin_system, acquire, parameters, 'nmr')

    # Build the same direct acquire input path
    spin_system = assume(spin_system, 'nmr')
    # DIV: 232ac40cbe94d0f8bba547
    H, _ = hamiltonian(spin_system)
    R = relaxation(spin_system)
    K = kinetics(spin_system)
    H = frqoffset(spin_system, H, parameters)
    fid_ref = acquire(spin_system, parameters, H, R, K)

    # Check that the context passes through the direct dynamics
    test_close(
        'liquid context FID',
        fid_ctx,
        fid_ref,
        1e-12,
        1e-12,
        'liquid() should reproduce direct acquire() for the same offset Liouvillian',
    )
