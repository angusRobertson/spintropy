"""
Tests the double-rotor context with acquire(). Syntax:

    test_ctx_doublerot_acquire()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test runs a tiny anisotropic one-spin double-rotation calculation
through doublerot() and checks the returned time-domain trace for basic
physical and dimensional invariants.

Translated from test_ctx_doublerot_acquire.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest

from spintropy import acquire, doublerot, num2str, state
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_ctx_doublerot_acquire():
    """doublerot() must project states into double-rotor space and run acquire()."""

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

    # Set up a tiny double-rotation acquisition
    parameters: dict[str, Any] = {}
    parameters['spins'] = ['1H']
    parameters['rho0'] = state(spin_system, 'L+', '1H')
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['decouple'] = []
    parameters['offset'] = 0
    parameters['sweep'] = 2000
    parameters['npoints'] = 3
    parameters['rate_outer'] = 800
    parameters['rate_inner'] = 2400
    parameters['rank_outer'] = 1
    parameters['rank_inner'] = 1
    # DIV: 962cd0d4e64c6c61ecf28f
    parameters['axis_outer'] = [np.sqrt(2 / 3), 0, np.sqrt(1 / 3)]
    parameters['axis_inner'] = [np.sqrt(20 - 2 * np.sqrt(30)), 0, np.sqrt(15 + 2 * np.sqrt(30))]
    parameters['grid'] = 'single_crystal'
    parameters['serial'] = True
    parameters['verbose'] = 0

    # Run the production double-rotor context
    fid = doublerot(spin_system, acquire, parameters, 'nmr')

    # Check the number of acquired points
    test_close(
        'doublerot FID length',
        np.size(fid),
        parameters['npoints'],
        0,
        0,
        'acquire() should return one point for each requested time sample',
    )

    # Check that the zero-time signal survives double-rotor projection
    # DIV: e51698c3ccdfa3ab2eca14
    fid_zero = (parameters['coil'].conj().T @ parameters['rho0'])[0, 0]
    test_close(
        'doublerot zero-time signal',
        fid[0],
        fid_zero,
        1e-12,
        1e-12,
        'double-rotor projection must preserve the initial coil overlap',
    )

    # Check that the acquired trace is finite
    test_true(
        'doublerot finite FID',
        np.all(np.isfinite(np.asarray(fid).ravel(order='F'))),
        'short double-rotor propagation should not produce NaN or Inf values',
    )

    # Add finite relaxation to the representation-parity cases
    inter['relaxation'] = ['t1_t2']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'secular'
    inter['r1_rates'] = [13]
    inter['r2_rates'] = [7]

    # Compare full FIDs in both Liouville bases with unequal rotor ranks
    for formalism in ['sphten-liouv', 'zeeman-liouv']:
        bas['formalism'] = formalism
        del bas['projections']
        # DIV: cd01c2b2a3b15f535a8c61
        inter_form = copy.deepcopy(inter)
        if formalism == 'zeeman-liouv':
            del inter_form['r1_rates']
            del inter_form['r2_rates']
            inter_form['relaxation'] = []
        spin_system = test_spin_system(sys, inter_form, bas)
        parameters['rho0'] = state(spin_system, 'L+', '1H')
        parameters['coil'] = state(spin_system, 'L+', '1H')
        parameters['rank_outer'] = 1
        parameters['rank_inner'] = 2
        parameters['npoints'] = 8
        for grid in ['single_crystal', 'rep_2ang_100pts_oct']:
            parameters['grid'] = grid
            # DIV: e56cd1a080d2c1feec886b
            for rates in np.array([[800.0, -800.0, 0.0], [2400.0, 1300.0, -1100.0]]).T:
                parameters['rate_outer'] = rates[0]
                parameters['rate_inner'] = rates[1]
                spin_system['sys']['enable'] = []
                reference = doublerot(spin_system, acquire, parameters, 'nmr')
                spin_system['sys']['enable'] = ['polyadic']
                observed = doublerot(spin_system, acquire, parameters, 'nmr')
                label = formalism + '/' + grid + '/' + num2str(rates[0])
                test_close(
                    label,
                    observed,
                    reference,
                    1e-8,
                    1e-8,
                    'signed rotor actions preserve the complete anisotropic FID',
                )
        parameters['grid'] = 'single_crystal'
        parameters['rank_outer'] = 0
        spin_system['sys']['enable'] = []
        reference = doublerot(spin_system, acquire, parameters, 'nmr')
        spin_system['sys']['enable'] = ['polyadic']
        observed = doublerot(spin_system, acquire, parameters, 'nmr')
        test_close(
            'zero-rank rotor',
            observed,
            reference,
            1e-8,
            1e-8,
            'a one-point rotor axis retains its zero derivative',
        )
        bas['projections'] = [+1]
