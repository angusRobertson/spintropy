"""
Tests relaxation-superoperator component splitting. Syntax:

    test_dynamic_rlx_split_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks that rlx_split() separates single-spin longitudinal,
single-spin transverse, and multi-spin relaxation blocks without overlap.

Translated from test_dynamic_rlx_split_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import lin2lm, rlx_split
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_dynamic_rlx_split_suite():
    """rlx_split() must partition longitudinal, transverse, and mixed relaxation components."""

    # Build a two-spin spherical-tensor Liouville basis
    sys = {}
    sys['magnet'] = 0
    sys['isotopes'] = ['1H', '1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0, 0]}
    inter['temperature'] = 300
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Interpret the basis using the same documented state categories
    L, M = lin2lm(spin_system['bas']['basis'])
    sso_mask = np.asarray(np.sum(spin_system['bas']['basis'].astype(bool), axis=1)).ravel() == 1
    mso_mask = np.asarray(np.sum(spin_system['bas']['basis'].astype(bool), axis=1)).ravel() > 1
    long_sso_mask = np.any((L > 0) & (M == 0), axis=1) & sso_mask
    tran_sso_mask = np.any((L > 0) & (M != 0), axis=1) & sso_mask

    # Build a diagonal relaxation matrix with a zero unit-state element
    matrix_dim = spin_system['bas']['basis'].shape[0]
    diag_vals = np.arange(1, matrix_dim + 1, dtype=float)
    diag_vals[~(long_sso_mask | tran_sso_mask | mso_mask)] = 0
    R = sps.spdiags(diag_vals, 0, matrix_dim, matrix_dim)

    # Build the mathematically expected non-overlapping blocks
    R1_ref = R.toarray()
    R1_ref[np.ix_(~long_sso_mask, ~long_sso_mask)] = 0
    R2_ref = R.toarray()
    R2_ref[np.ix_(~tran_sso_mask, ~tran_sso_mask)] = 0
    Rm_ref = R.toarray()
    Rm_ref[np.ix_(~mso_mask, ~mso_mask)] = 0

    # Split the relaxation superoperator with the production helper
    R1, R2, Rm = rlx_split(spin_system, R)

    # Check the three blocks against their category masks
    test_close('longitudinal block', R1, R1_ref, 0, 0, 'R1 must contain only single-spin longitudinal states')
    test_close('transverse block', R2, R2_ref, 0, 0, 'R2 must contain only single-spin transverse states')
    test_close('mixed block', Rm, Rm_ref, 0, 0, 'Rm must contain only multi-spin, or otherwise mixed, states')
    test_close(
        'block partition',
        R1 + R2 + Rm,
        R,
        0,
        0,
        'the split relaxation blocks must exactly reconstruct a diagonal category-partitioned matrix',
    )
