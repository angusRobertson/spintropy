"""
Tests angular-momentum and matrix indexing helpers. Syntax:

    test_indexing_roundtrip_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks that linear and structured index representations are
mutually consistent for spherical tensors, Wigner functions, and matrix
serpentine indexing.

Translated from test_indexing_roundtrip_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import kq2lin, lin2kq, lin2lm, lin2lmn, lm2lin, lmn2lin, serpentine
from spintropy.tests.lib.test_close import test_close

pytestmark = pytest.mark.physics


def test_indexing_roundtrip_suite():
    """indexing helpers must be exact inverses on valid integer domains."""

    # Linear spin-state indexing is zero-based and ordered by increasing L
    # DIV: 4992565a71acdd4b7c07cd
    state_idx = np.arange(0, 25)
    ang_mom, proj = lin2lm(state_idx)
    test_close(
        'lin2lm/lm2lin inverse',
        lm2lin(ang_mom, proj),
        state_idx,
        0,
        0,
        'LM state indexing must round-trip exactly',
    )
    test_close(
        'lin2lm first ranks',
        ang_mom[0:9],
        np.array([0, 1, 1, 1, 2, 2, 2, 2, 2]),
        0,
        0,
        'linear LM indexing lists ranks as 0, then the three rank-1 states, then rank 2',
    )
    test_close(
        'lin2lm first projections',
        proj[0:9],
        np.array([0, 1, 0, -1, 2, 1, 0, -1, -2]),
        0,
        0,
        'within each rank, projections are listed in decreasing M order',
    )

    # Wigner D-function indexing is zero-based and ordered by increasing L, then M, then N
    # DIV: 6c1624544dec9c2790e9f2
    wigner_idx = np.arange(0, 35)
    wigner_rank, wigner_left, wigner_right = lin2lmn(wigner_idx)
    test_close(
        'lin2lmn/lmn2lin inverse',
        lmn2lin(wigner_rank, wigner_left, wigner_right),
        wigner_idx,
        0,
        0,
        'LMN Wigner-function indexing must round-trip exactly',
    )

    # Stack the nine entries the .m slices out, and the table they must equal
    wigner_block = np.vstack([wigner_rank[1:10], wigner_left[1:10], wigner_right[1:10]])
    # fmt: off
    wigner_block_ref = np.vstack([np.ones(9, dtype=int),
                                  np.array([ 1,  1,  1,  0,  0,  0, -1, -1, -1]),
                                  np.array([ 1,  0, -1,  1,  0, -1,  1,  0, -1])])
    # fmt: on
    # DIV: 3281aef9b386d2a528e9b1
    test_close(
        'lin2lmn rank-one block',
        wigner_block,
        wigner_block_ref,
        0,
        0,
        'rank-one Wigner functions are ordered by decreasing M and, within each M, decreasing N',
    )

    # Serpentine matrix indexing has documented triangular scan order
    serp_one = serpentine(4, 1)
    serp_zero = serpentine(4, 0)
    # fmt: off
    serp_one_ref = np.array([[1,  3,  6, 10],
                             [2,  5,  9, 13],
                             [4,  8, 12, 15],
                             [7, 11, 14, 16]])
    # fmt: on
    test_close(
        'serpentine base one',
        serp_one,
        serp_one_ref,
        0,
        0,
        'base-one serpentine indexing follows anti-diagonal triangular ordering',
    )
    test_close(
        'serpentine base zero',
        serp_zero,
        serp_one_ref - 1,
        0,
        0,
        'base-zero serpentine indexing is the base-one table shifted by one',
    )

    # Serpentine k,q coordinates and linear indices must be exact inverses in both bases
    dim = 4
    serp_idx_one = np.arange(1, dim**2 + 1)
    row_one, col_one = lin2kq(dim, serp_idx_one, 1)
    test_close(
        'lin2kq/kq2lin base one',
        kq2lin(dim, row_one, col_one, 1),
        serp_idx_one,
        0,
        0,
        'base-one serpentine matrix indexing must round-trip exactly',
    )
    serp_idx_zero = np.arange(0, dim**2)
    row_zero, col_zero = lin2kq(dim, serp_idx_zero, 0)
    test_close(
        'lin2kq/kq2lin base zero',
        kq2lin(dim, row_zero, col_zero, 0),
        serp_idx_zero,
        0,
        0,
        'base-zero serpentine matrix indexing must round-trip exactly',
    )
