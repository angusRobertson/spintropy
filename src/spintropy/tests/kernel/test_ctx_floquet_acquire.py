"""
Tests the Floquet context with acquire(). Syntax:

    test_ctx_floquet_acquire()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test runs a tiny anisotropic one-spin MAS calculation through
floquet() and checks the returned time-domain trace for basic physical
and dimensional invariants.

Translated from test_ctx_floquet_acquire.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from spintropy import acquire, floquet, state
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_ctx_floquet_acquire():
    """floquet() must project states into Floquet space and run acquire()."""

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

    # Set up a tiny Floquet acquisition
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
    parameters['grid'] = 'leb_2ang_rank_5'
    parameters['serial'] = True
    parameters['verbose'] = 0

    # Run the production Floquet context
    fid = floquet(spin_system, acquire, parameters, 'nmr')

    # Check the number of acquired points
    test_close(
        'floquet FID length',
        np.size(fid),
        parameters['npoints'],
        0,
        0,
        'acquire() should return one point for each requested time sample',
    )

    # Check that the zero-time signal survives Floquet projection
    # DIV: a18a84844665bae4539df9
    fid_zero = (parameters['coil'].conj().T @ parameters['rho0'])[0, 0]
    test_close(
        'floquet zero-time signal',
        fid[0],
        fid_zero,
        1e-12,
        1e-12,
        'Floquet-space projection must preserve the initial coil overlap',
    )

    # Check that the acquired trace is finite
    test_true(
        'floquet finite FID',
        np.all(np.isfinite(np.asarray(fid).ravel(order='F'))),
        'short Floquet propagation should not produce NaN or Inf values',
    )
