"""Tests for kernel/utilities/sinkhole.py: the caller's Liouvillian is not written to.

sinkhole.m reads `L(:,states)=0;` and MATLAB passes L by value, so the caller's
L keeps its columns and only the returned matrix has them zeroed. The identity
checked is that the input is unchanged after the call and that the output is
the input with exactly the requested columns zeroed, for dense, CSC and LIL
inputs (a LIL matrix is its own tolil() unless a copy is asked for).

Coverage: SCOPE31-PARTIAL -- this pins the by-value behaviour and the zeroed
columns. The grumble messages are not covered.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import sinkhole

SPIN_SYSTEM = {'bas': {'formalism': 'sphten-liouv', 'basis': np.zeros((3, 1), dtype=int)}}


def _liouvillian():
    return np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])


def _expected():
    return np.array([[1.0, 0.0, 0.0], [4.0, 0.0, 0.0], [7.0, 0.0, 0.0]])


class TestTheCallersMatrixIsNotWritten:
    """MATLAB's L(:,states)=0 edits a local copy."""

    def test_a_dense_input_is_unchanged(self):
        L = _liouvillian()
        sinkhole(SPIN_SYSTEM, L, [1, 2])
        np.testing.assert_array_equal(L, _liouvillian())

    def test_the_dense_result_is_a_new_array_with_the_columns_zeroed(self):
        L = _liouvillian()
        L_sink = sinkhole(SPIN_SYSTEM, L, [1, 2])
        assert L_sink is not L
        np.testing.assert_array_equal(L_sink, _expected())

    def test_a_csc_input_is_unchanged(self):
        L = sps.csc_matrix(_liouvillian())
        L_sink = sinkhole(SPIN_SYSTEM, L, [1, 2])
        np.testing.assert_array_equal(L.toarray(), _liouvillian())
        np.testing.assert_array_equal(L_sink.toarray(), _expected())

    def test_a_lil_input_is_unchanged(self):
        L = sps.lil_matrix(_liouvillian())
        L_sink = sinkhole(SPIN_SYSTEM, L, [1, 2])
        np.testing.assert_array_equal(L.toarray(), _liouvillian())
        np.testing.assert_array_equal(L_sink.toarray(), _expected())

    def test_the_original_and_the_sinkholed_matrix_can_be_kept_side_by_side(self):
        L = _liouvillian()
        first = sinkhole(SPIN_SYSTEM, L, [1])
        second = sinkhole(SPIN_SYSTEM, L, [2])
        np.testing.assert_array_equal(first[:, 2], L[:, 2])
        np.testing.assert_array_equal(second[:, 1], L[:, 1])

    def test_a_read_only_dense_input_is_accepted(self):
        L = _liouvillian()
        L.setflags(write=False)
        np.testing.assert_array_equal(sinkhole(SPIN_SYSTEM, L, [1, 2]), _expected())

    def test_a_complex_lil_input_returns_complex_csc_and_stays_lil(self):
        L = sps.lil_matrix(1j * _liouvillian())
        L_sink = sinkhole(SPIN_SYSTEM, L, [1, 2])
        assert L.format == 'lil'
        assert L_sink.format == 'csc'
        assert L_sink.dtype == complex
        np.testing.assert_array_equal(L.toarray(), 1j * _liouvillian())
        np.testing.assert_array_equal(L_sink.toarray(), 1j * _expected())

    def test_the_sum_of_the_kept_and_the_zeroed_parts_is_the_input(self):
        L = sps.lil_matrix(_liouvillian())
        keep_first = sinkhole(SPIN_SYSTEM, L, [1, 2])
        keep_rest = sinkhole(SPIN_SYSTEM, L, [0])
        np.testing.assert_array_equal((keep_first + keep_rest).toarray(), _liouvillian())
