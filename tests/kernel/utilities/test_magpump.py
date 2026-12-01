"""Tests for kernel/utilities/magpump.py: the caller's relaxation matrix is not written to.

magpump.m reads `R(:,1)=R(:,1)+rate*rho;` and MATLAB passes R by value, so the
caller's R keeps its first column and only the returned matrix is pumped. The
identities checked are that the input is bit-for-bit unchanged after the call,
that the output is the input plus rate*rho in column 0, and that the dense and
sparse branches agree.

Coverage: SCOPE31-PARTIAL -- this pins the by-value behaviour of both branches
and one grumble message. The remaining grumble messages are not covered.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import magpump

SPIN_SYSTEM = {'bas': {'formalism': 'sphten-liouv'}}


class TestTheCallersMatrixIsNotWritten:
    """MATLAB's R(:,1)=... edits a local copy."""

    def test_a_dense_input_is_unchanged(self):
        R = np.arange(9.0).reshape(3, 3)
        R_before = R.copy()
        magpump(SPIN_SYSTEM, R, np.array([0.0, 2.0, -1.0]), 0.25)
        np.testing.assert_array_equal(R, R_before)

    def test_the_dense_result_is_a_new_array_with_the_pumped_column(self):
        R = np.zeros((3, 3))
        pumped = magpump(SPIN_SYSTEM, R, np.array([0.0, 2.0, -1.0]), 0.25)
        assert pumped is not R
        np.testing.assert_array_equal(pumped, [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [-0.25, 0.0, 0.0]])

    def test_pumping_twice_from_one_dense_matrix_gives_the_same_answer(self):
        R = np.zeros((3, 3))
        rho = np.array([0.0, 2.0, -1.0])
        first = magpump(SPIN_SYSTEM, R, rho, 0.25)
        second = magpump(SPIN_SYSTEM, R, rho, 0.25)
        np.testing.assert_array_equal(first, second)

    def test_a_sparse_input_is_unchanged(self):
        R = sps.csc_matrix(np.arange(9.0).reshape(3, 3))
        R_before = R.toarray()
        pumped = magpump(SPIN_SYSTEM, R, np.array([0.0, 2.0, -1.0]), 0.25)
        np.testing.assert_array_equal(R.toarray(), R_before)
        np.testing.assert_array_equal(pumped.toarray()[:, 0], R_before[:, 0] + 0.25 * np.array([0.0, 2.0, -1.0]))

    def test_dense_and_sparse_agree(self):
        R = np.arange(9.0).reshape(3, 3)
        rho = np.array([0.0, 2.0, -1.0])
        dense = magpump(SPIN_SYSTEM, R, rho, 0.25)
        sparse = magpump(SPIN_SYSTEM, sps.csc_matrix(R), rho, 0.25)
        np.testing.assert_array_equal(dense, sparse.toarray())


class TestTheGrumbleFires:
    def test_the_unit_state_cannot_be_pumped(self):
        with pytest.raises(ValueError, match='unit state cannot be pumped'):
            magpump(SPIN_SYSTEM, np.zeros((3, 3)), np.array([1.0, 0.0, 0.0]), 0.25)
