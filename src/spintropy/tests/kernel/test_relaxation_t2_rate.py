"""
Tests phenomenological T2 relaxation rate. Syntax:

    test_relaxation_t2_rate()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks that the t1_t2 relaxation model gives transverse L+ order
the negative generator eigenvalue corresponding to the specified R2 rate.

Translated from test_relaxation_t2_rate.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import pytest

from spintropy import relaxation, state
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_relaxation_t2_rate():
    """the t1_t2 model must assign transverse magnetisation the generator eigenvalue -R2."""

    # Build a one-spin relaxation system
    sys = {}
    sys['magnet'] = 14.1
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0]}
    inter['relaxation'] = ['t1_t2']
    inter['r1_rates'] = [2.0]
    inter['r2_rates'] = [7.0]
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'secular'
    inter['temperature'] = 298
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Build relaxation superoperator and transverse state
    R = relaxation(spin_system)
    rho = state(spin_system, 'L+', '1H')
    # DIV: a357f625b395e3a307cb66
    Rrho = R @ rho

    # Check that L+ is an eigenstate with the negative R2 generator eigenvalue
    test_close(
        'R2 eigenvalue on L+',
        Rrho,
        -7.0 * rho,
        1e-12,
        1e-12,
        'decay generators have negative eigenvalues, with magnitude R2',
    )
