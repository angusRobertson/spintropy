"""
Tests the single-rotor context with acquire(). Syntax:

    test_ctx_singlerot_acquire()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test runs a tiny anisotropic one-spin MAS calculation through
singlerot() and checks the returned time-domain trace for basic
physical and dimensional invariants.

Translated from test_ctx_singlerot_acquire.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from spintropy import acquire, singlerot, state
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_ctx_singlerot_acquire():
    """singlerot() must project states into rotor space and run acquire()."""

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

    # Set up a tiny MAS acquisition
    parameters: dict[str, Any] = {}
    parameters['spins'] = ['1H']
    parameters['rho0'] = state(spin_system, 'L+', '1H')
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['decouple'] = []
    parameters['offset'] = 0
    parameters['sweep'] = 2000
    parameters['npoints'] = 3
    parameters['rate'] = 1000
    parameters['axis'] = [1, 1, 1]
    parameters['max_rank'] = 1
    parameters['grid'] = 'single_crystal'
    parameters['serial'] = True
    parameters['verbose'] = 0

    # Run the production single-rotor context
    fid = singlerot(spin_system, acquire, parameters, 'nmr')

    # Check the number of acquired points
    test_close(
        'singlerot FID length',
        np.size(fid),
        parameters['npoints'],
        0,
        0,
        'acquire() should return one point for each requested time sample',
    )

    # Check that the zero-time signal survives state projection
    # DIV: 94c850e40957ae99c3fffe
    fid_zero = (parameters['coil'].conj().T @ parameters['rho0'])[0, 0]
    test_close(
        'singlerot zero-time signal',
        fid[0],
        fid_zero,
        1e-12,
        1e-12,
        'rotor-space projection must preserve the initial coil overlap',
    )

    # Check that the acquired trace is finite
    test_true(
        'singlerot finite FID',
        np.all(np.isfinite(np.asarray(fid).ravel(order='F'))),
        'short MAS propagation should not produce NaN or Inf values',
    )
