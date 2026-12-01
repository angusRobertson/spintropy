"""Tests for kernel/grids/grid_fibon.py: a whole-number float parm is a count.

MATLAB has one numeric class, so `grid_fibon('zcw', 5.0)` is `grid_fibon('zcw', 5)`, and returns the 13-point
Zaremba grid (the seventh Fibonacci number). The validation accepts the whole-number float for that reason, and the
`'zcw'` branch uses it as the count of its Fibonacci loop.

Coverage: SCOPE31-PARTIAL - this pins the whole-number float parm for the three grid types.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import grid_fibon


class TestAWholeNumberFloatParm:
    """`parm=5.0` is `parm=5`, for every grid type."""

    @pytest.mark.parametrize('grid_type', ['fib', 'zcw', 'zcwn'])
    def test_the_float_parm_gives_the_integer_parms_grid(self, grid_type):
        alps_float, bets_float, gams_float, _, _ = grid_fibon(grid_type, 5.0, compute_weights=False)
        alps_int, bets_int, gams_int, _, _ = grid_fibon(grid_type, 5, compute_weights=False)
        np.testing.assert_array_equal(alps_float, alps_int)
        np.testing.assert_array_equal(bets_float, bets_int)
        np.testing.assert_array_equal(gams_float, gams_int)

    def test_the_zaremba_grid_has_the_fibonacci_point_count(self):
        alps, bets, gams, _, _ = grid_fibon('zcw', 5.0, compute_weights=False)
        assert alps.shape == bets.shape == gams.shape == (13,)

    def test_the_weights_of_a_float_parm_equal_the_integer_parms(self):
        _, _, _, weights_float, _ = grid_fibon('zcw', 4.0)
        _, _, _, weights_int, _ = grid_fibon('zcw', 4)
        np.testing.assert_array_equal(weights_float, weights_int)

    def test_numpy_integers_and_floats_still_work(self):
        want = grid_fibon('zcw', 5, compute_weights=False)
        for parm in (np.int64(5), np.float64(5.0)):
            got = grid_fibon('zcw', parm, compute_weights=False)
            for want_array, got_array in zip(want[:3], got[:3]):
                np.testing.assert_array_equal(got_array, want_array)
