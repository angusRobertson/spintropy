"""Tests for kernel/indexing/lin2lmn.py, the linear index of a Wigner D function to its (L, M, N).

Target: src/spintropy/kernel/indexing/lin2lmn.py

The Wigner D functions of rank L number (2L+1)^2, so the counts per rank, the range of
the labels, and the inverse by lmn2lin, a separate function, hold whatever the index order is.

The labels past the int64 wrap were measured in MATLAB R2025b, at the
one-based index one above each zero-based index used here.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import lin2lmn, lmn2lin

PAST_THE_WRAP = [
    pytest.param(112481499, (438, -69, 328), id='the first index whose square wraps'),
    pytest.param(120000000, (448, 323, -387), id='well past the wrap'),
    pytest.param(10**15, (90856, 85470, 22810), id='near the top of the exact doubles'),
]


class TestPastTheInt64Wrap:
    """MATLAB's index is a double, so `729*I.^2` cannot wrap; an int64 square would from `I = 112481500`."""

    @pytest.mark.parametrize('idx, labels', PAST_THE_WRAP)
    def test_an_array_gets_matlabs_labels(self, idx, labels):
        ang_mom, left_proj, right_proj = lin2lmn(np.array([idx]))
        assert (ang_mom[0], left_proj[0], right_proj[0]) == labels
        assert np.issubdtype(ang_mom.dtype, np.integer)
        assert np.issubdtype(right_proj.dtype, np.integer)

    @pytest.mark.parametrize('idx, labels', PAST_THE_WRAP)
    def test_a_python_int_gets_matlabs_labels(self, idx, labels):
        assert tuple(int(part) for part in lin2lmn(idx)) == labels

    @pytest.mark.parametrize('idx, labels', PAST_THE_WRAP)
    def test_the_labels_invert(self, idx, labels):
        assert lmn2lin(*labels) == idx


class TestTheInverseOfLmn2lin:
    def test_every_label_up_to_rank_eight_round_trips(self):
        labels = [
            (rank, left, right)
            for rank in range(9)
            for left in range(-rank, rank + 1)
            for right in range(-rank, rank + 1)
        ]
        ang_mom, left_proj, right_proj = (np.array(part) for part in zip(*labels))
        indices = lmn2lin(ang_mom, left_proj, right_proj)

        # The indices are the consecutive integers from zero
        np.testing.assert_array_equal(np.sort(indices), np.arange(len(labels)))

        # The conversion inverts them, whatever their order
        recovered = lin2lmn(indices)
        np.testing.assert_array_equal(recovered[0], ang_mom)
        np.testing.assert_array_equal(recovered[1], left_proj)
        np.testing.assert_array_equal(recovered[2], right_proj)

    def test_the_first_indices_are_the_house_convention(self):
        assert tuple(int(part) for part in lin2lmn(0)) == (0, 0, 0)

    def test_an_array_keeps_its_shape(self):
        result = lin2lmn(np.arange(4).reshape(2, 2))
        assert all(part.shape == (2, 2) for part in result)

    def test_a_whole_float_gives_the_labels_of_the_int(self):
        from_float = lin2lmn(np.array([5.0, 77.0, 120000000.0]))
        from_int = lin2lmn(np.array([5, 77, 120000000]))
        for float_part, int_part in zip(from_float, from_int):
            np.testing.assert_array_equal(float_part, int_part)


class TestTheGrumble:
    @pytest.mark.parametrize('idx', [-1, np.array([0, -3]), 1.5, np.array([0.5])])
    def test_a_bad_index_is_refused(self, idx):
        with pytest.raises(ValueError, match='non-negative integers'):
            lin2lmn(idx)


# Written beside the tests above when the supported versions were walked; they hold on any eigensolver
def test_it_inverts_lmn2lin_with_integer_labels_in_range():
    indices = np.arange(6000)
    ang_mom, left_proj, right_proj = lin2lmn(indices)
    for labels in (ang_mom, left_proj, right_proj):
        assert np.issubdtype(labels.dtype, np.integer)
    assert np.all(np.abs(left_proj) <= ang_mom)
    assert np.all(np.abs(right_proj) <= ang_mom)
    np.testing.assert_array_equal(lmn2lin(ang_mom, left_proj, right_proj), indices)


def test_each_rank_holds_its_square_of_functions_once():
    ang_mom, left_proj, right_proj = lin2lmn(np.arange(286))
    for rank in range(6):
        in_rank = ang_mom == rank
        assert np.count_nonzero(in_rank) == (2 * rank + 1) ** 2
        pairs = set(zip(left_proj[in_rank].tolist(), right_proj[in_rank].tolist()))
        assert len(pairs) == (2 * rank + 1) ** 2


def test_the_left_projection_falls_as_the_rank_page_is_read():
    """Rank 1 is a page of nine functions, read one column at a time, from left projection +1 down."""

    _, left_proj, _ = lin2lmn(np.arange(1, 10))
    np.testing.assert_array_equal(left_proj, [1, 1, 1, 0, 0, 0, -1, -1, -1])
