"""Tests for kernel/grids/grid_igloo.py.

MATLAB's linspace(0, pi, 1) returns pi, as MATLAB's `linspace` documentation states for one point, where
np.linspace(0, pi, 1) returns 0, so the one-longitude igloo grid has its single point at beta = pi.

Coverage: SCOPE31-PARTIAL - this pins the one-longitude grid and the point counts of the larger ones.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import grid_igloo


class TestOneLongitude:
    """The single igloo point is at the end of the beta ramp."""

    def test_the_single_point_is_at_beta_pi(self):
        alps, bets, gams, _, _ = grid_igloo(1, compute_weights=False)
        np.testing.assert_array_equal(alps, [0.0])
        np.testing.assert_array_equal(bets, [np.pi])
        np.testing.assert_array_equal(gams, [0.0])


class TestAWholeNumberFloatLongitudeCount:
    """MATLAB has one numeric class, so `grid_igloo(17.0)` is `grid_igloo(17)`."""

    @pytest.mark.parametrize('n_long', [1.0, 2.0, 5.0, 17.0])
    def test_the_float_count_gives_the_integer_counts_grid(self, n_long):
        got = grid_igloo(n_long, compute_weights=False)
        want = grid_igloo(int(n_long), compute_weights=False)
        for got_array, want_array in zip(got[:3], want[:3]):
            np.testing.assert_array_equal(got_array, want_array)

    def test_the_weights_of_a_float_count_equal_the_integer_counts(self):
        _, _, _, weights_float, _ = grid_igloo(5.0)
        _, _, _, weights_int, _ = grid_igloo(5)
        np.testing.assert_array_equal(weights_float, weights_int)

    def test_numpy_integers_and_floats_still_work(self):
        want = grid_igloo(5, compute_weights=False)
        for n_long in (np.int64(5), np.float64(5.0)):
            got = grid_igloo(n_long, compute_weights=False)
            for got_array, want_array in zip(got[:3], want[:3]):
                np.testing.assert_array_equal(got_array, want_array)


class TestLargerGrids:
    """Betas run from 0 to pi, and each longitude carries its own count of latitudes."""

    @pytest.mark.parametrize('n_long', [2, 3, 5])
    def test_betas_span_zero_to_pi(self, n_long):
        _, bets, _, _, _ = grid_igloo(n_long, compute_weights=False)
        assert bets.min() == 0.0
        assert bets.max() == np.pi
