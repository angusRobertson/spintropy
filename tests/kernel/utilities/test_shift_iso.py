"""Tests for kernel/utilities/shift_iso.py: the caller's tensor list is not written to.

shift_iso.m assigns into a cell array that MATLAB passes by value, so the
caller's array keeps its original isotropic parts unless the caller takes the
return value. The identity checked is that replacing an isotropic part of three
by ten adds seven to each diagonal element of diag(1, 2, 6), while the input
list and its arrays are unchanged and the untouched tensors are returned as
they were.

Coverage: SCOPE31-PARTIAL -- this pins the by-value behaviour and the
replacement identity. The grumble messages are not covered.
"""

from __future__ import annotations

import numpy as np

from spintropy import shift_iso


def _tensors():
    return [np.diag([1.0, 2.0, 6.0]), np.eye(3)]


class TestTheCallersListIsNotWritten:
    """MATLAB's tensors{n}=... edits a local copy of the cell array."""

    def test_the_input_list_keeps_its_original_arrays(self):
        original = _tensors()
        first_array = original[0]
        shift_iso(original, 0, 10)
        assert original[0] is first_array
        np.testing.assert_array_equal(original[0], np.diag([1.0, 2.0, 6.0]))
        np.testing.assert_array_equal(original[1], np.eye(3))

    def test_the_result_is_a_new_list_with_the_new_isotropic_part(self):
        original = _tensors()
        shifted = shift_iso(original, 0, 10)
        assert shifted is not original
        np.testing.assert_allclose(shifted[0], np.diag([8.0, 9.0, 13.0]), rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(shifted[1], np.eye(3))

    def test_two_calls_on_one_list_give_the_same_answer(self):
        original = _tensors()
        first = shift_iso(original, 0, 10)
        second = shift_iso(original, 0, 10)
        np.testing.assert_array_equal(first[0], second[0])

    def test_a_missing_tensor_stays_missing_in_both_lists(self):
        original = [None, np.diag([1.0, 2.0, 6.0])]
        shifted = shift_iso(original, 1, 10)
        assert original[0] is None and shifted[0] is None
        np.testing.assert_array_equal(original[1], np.diag([1.0, 2.0, 6.0]))
