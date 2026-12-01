"""Tests for experiments/pseudocon/multipack.py: a single rank given as a plain number.

A MATLAB scalar is a 1x1 row, so `multipack.m` takes `multipack(2,0:4)` and returns a
1x1 cell. A rank list of one in any numpy spelling, a zero-dimensional array included,
is the same input. The reference answers below come from running the `.m` under MATLAB
R2025b.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.experiments.pseudocon.multipack import multipack


class TestASingleRank:
    @pytest.mark.parametrize(
        'rank',
        [2, np.int64(2), np.asarray(2), 2.0, np.array([[2]])],
        ids=['int', 'numpy', '0-d', 'float', '1x1'],
    )
    def test_a_scalar_rank_gives_what_the_m_gives(self, rank):
        """multipack(2,0:4) is a one-element cell holding [0 1 2 3 4]."""
        packed = multipack(rank, np.arange(5.0))
        assert len(packed) == 1
        assert np.array_equal(packed[0], [0.0, 1.0, 2.0, 3.0, 4.0])

    def test_a_scalar_rank_and_a_scalar_moment(self):
        """multipack(0,0.28) is a one-element cell holding 0.28, which moments(1:1) reads."""
        packed = multipack(0, 0.28)
        assert len(packed) == 1
        assert np.array_equal(packed[0], [0.28])


class TestWhatWorkedBefore:
    def test_a_one_element_list_gives_a_vector(self):
        packed = multipack([2], np.arange(5.0))
        assert len(packed) == 1
        assert packed[0].shape == (5,)
        assert np.array_equal(packed[0], np.arange(5.0))

    def test_the_stream_is_cut_by_rank(self):
        packed = multipack([0, 1, 2], np.arange(9.0))
        assert [entry.tolist() for entry in packed] == [[0.0], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0, 8.0]]

    def test_the_entries_are_copies(self):
        moments = np.arange(5.0)
        multipack(2, moments)[0][0] = 99.0
        assert moments[0] == 0.0


class TestTheGrumbleDidNotMove:
    def test_a_scalar_rank_needs_its_own_number_of_moments(self):
        with pytest.raises(ValueError, match='does not match the declared ranks'):
            multipack(2, np.arange(4.0))

    def test_a_negative_scalar_is_refused(self):
        with pytest.raises(ValueError, match='non-negative integers'):
            multipack(-1, np.arange(1.0))

    def test_a_fractional_scalar_is_refused(self):
        with pytest.raises(ValueError, match='non-negative integers'):
            multipack(0.5, np.arange(2.0))

    def test_a_repeated_rank_is_refused(self):
        with pytest.raises(ValueError, match='unique'):
            multipack([1, 1], np.arange(6.0))

    def test_a_column_of_two_ranks_stays_an_error(self):
        """The .m's isrow refuses a column, so only the single rank became a row in the body."""
        with pytest.raises((ValueError, TypeError)):
            multipack(np.array([[0], [1]]), np.arange(4.0))
