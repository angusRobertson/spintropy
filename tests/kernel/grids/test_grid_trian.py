"""Tests for kernel/grids/grid_trian.py: a whole-number float n is a level count, and the points come in MATLAB's order.

MATLAB has one numeric class, so `grid_trian('stoll', 9.0)` is `grid_trian('stoll', 9)`. The validation accepts the
whole-number float for that reason, and every branch loops with `range(n + 1)`.

`grid_trian.m` writes 0/0 at the octants' poles, the NaN it gives removes those points through the mask, and the caps
put the poles back at the end of the grid. The numbers below are what `grid_trian.m` printed under R2025b.

Coverage: SCOPE31-PARTIAL - this pins the whole-number float n and the order of the points, for the three grid types.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import grid_trian


class TestAWholeNumberFloatN:
    """`n=9.0` is `n=9`, for every grid type."""

    @pytest.mark.parametrize('grid_type', ['asg', 'sophe', 'stoll'])
    def test_the_float_n_gives_the_integer_ns_grid(self, grid_type):
        alps_float, bets_float, gams_float, _, _ = grid_trian(grid_type, 9.0, compute_weights=False)
        alps_int, bets_int, gams_int, _, _ = grid_trian(grid_type, 9, compute_weights=False)
        np.testing.assert_array_equal(alps_float, alps_int)
        np.testing.assert_array_equal(bets_float, bets_int)
        np.testing.assert_array_equal(gams_float, gams_int)

    def test_the_stoll_grid_is_not_empty(self):
        alps, bets, gams, _, _ = grid_trian('stoll', 9.0, compute_weights=False)
        assert alps.shape == bets.shape == gams.shape
        assert alps.size > 0

    def test_the_weights_of_a_float_n_equal_the_integer_ns(self):
        _, _, _, weights_float, _ = grid_trian('sophe', 3.0)
        _, _, _, weights_int, _ = grid_trian('sophe', 3)
        np.testing.assert_array_equal(weights_float, weights_int)

    def test_numpy_integers_and_floats_still_work(self):
        want = grid_trian('stoll', 4, compute_weights=False)
        for n in (np.int64(4), np.float64(4.0)):
            got = grid_trian('stoll', n, compute_weights=False)
            for want_array, got_array in zip(want[:3], got[:3]):
                np.testing.assert_array_equal(got_array, want_array)


QUARTER = np.pi / 4
HALF = np.pi / 2

# fmt: off
MATLAB_GRIDS = {
    ('sophe', 1): (
        [HALF, HALF, HALF, HALF, 0, np.pi],
        [0, HALF, np.pi, -HALF, 0, 0],
    ),
    ('sophe', 2): (
        [QUARTER, QUARTER, HALF, HALF, HALF, QUARTER, HALF, HALF, QUARTER,
         HALF, HALF, HALF, 3 * QUARTER, 3 * QUARTER, 3 * QUARTER, 3 * QUARTER, 0, np.pi],
        [0, HALF, 0, QUARTER, HALF, np.pi, np.pi, 3 * QUARTER, -HALF,
         -QUARTER, -HALF, -3 * QUARTER, 0, HALF, np.pi, -HALF, 0, 0],
    ),
    ('stoll', 1): (
        [0, np.pi, HALF, HALF, HALF, HALF],
        [0, 0, 0, np.pi, HALF, 3 * HALF],
    ),
    ('stoll', 2): (
        [QUARTER, QUARTER, HALF, QUARTER, HALF, QUARTER, HALF, HALF,
         3 * QUARTER, 3 * QUARTER, 3 * QUARTER, 3 * QUARTER, 0, np.pi, HALF, HALF, HALF, HALF],
        [0, HALF, QUARTER, np.pi, 3 * QUARTER, -HALF, -QUARTER, -3 * QUARTER,
         0, HALF, np.pi, -HALF, 0, 0, 0, np.pi, HALF, 3 * HALF],
    ),
    ('asg', 2): (
        [0, QUARTER, HALF, QUARTER, HALF, HALF, QUARTER, HALF, HALF,
         QUARTER, HALF, HALF, HALF, np.pi, 3 * QUARTER, 3 * QUARTER, 3 * QUARTER, 3 * QUARTER],
        [0, HALF, HALF, 0, QUARTER, 0, np.pi, 3 * QUARTER, np.pi,
         -HALF, -HALF, -QUARTER, -3 * QUARTER, 0, HALF, 0, np.pi, -HALF],
    ),
}

MATLAB_WEIGHTS_SOPHE_2 = [
    0.059941505227362732, 0.059941505227362718, 0.046783656211941221, 0.059941505227362711, 0.046783656211941214,
    0.059941505227362732, 0.046783656211941228, 0.059941505227362711, 0.059941505227362732, 0.059941505227362718,
    0.046783656211941221, 0.059941505227362732, 0.059941505227362732, 0.059941505227362732, 0.059941505227362732,
    0.059941505227362732, 0.046783656211941207, 0.046783656211941228,
]
# fmt: on


class TestThePointsComeInMatlabsOrder:
    """The caps are the last points of a capped grid, and each point sits at the index `grid_trian.m` gives it."""

    @pytest.mark.parametrize('grid_type, n', list(MATLAB_GRIDS), ids=lambda value: str(value))
    def test_the_angles_are_matlabs_index_by_index(self, grid_type, n):
        alps, bets, gams, _, _ = grid_trian(grid_type, n, compute_weights=False)
        want_bets, want_gams = MATLAB_GRIDS[grid_type, n]
        np.testing.assert_allclose(bets, want_bets, rtol=0, atol=1e-14)
        np.testing.assert_allclose(gams, want_gams, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(alps, np.zeros(len(want_bets)))

    def test_the_weights_follow_the_points(self):
        _, _, _, weights, _ = grid_trian('sophe', 2)
        np.testing.assert_allclose(np.ravel(weights), MATLAB_WEIGHTS_SOPHE_2, rtol=0, atol=1e-12)

    @pytest.mark.parametrize('grid_type', ['sophe', 'stoll'])
    @pytest.mark.parametrize('n', [1, 2, 3, 5, 9])
    def test_every_point_appears_once_and_no_angle_is_nan(self, grid_type, n):
        _, bets, gams, _, _ = grid_trian(grid_type, n, compute_weights=False)
        assert bets.size == 4 * n**2 + 2
        assert not np.any(np.isnan(bets)) and not np.any(np.isnan(gams))
        points = np.column_stack([np.sin(bets) * np.cos(gams), np.sin(bets) * np.sin(gams), np.cos(bets)])
        assert np.unique(np.round(points, decimals=12) + 0.0, axis=0).shape[0] == bets.size

    def test_the_stoll_south_of_y_pole_keeps_its_gamma_of_three_half_pi(self):
        _, _, gams, _, _ = grid_trian('stoll', 3, compute_weights=False)
        assert gams[-1] == 3.0 * np.pi / 2.0

    @pytest.mark.parametrize('grid_type', ['sophe', 'stoll', 'asg'])
    def test_the_weights_of_a_grid_sum_to_one(self, grid_type):
        _, _, _, weights, _ = grid_trian(grid_type, 4)
        assert np.sum(weights) == pytest.approx(1.0, abs=1e-12)


# fmt: off
MATLAB_SOPHE_3_BETS = [
    0.5235987755982987, 0.5235987755982987, 1.0471975511965974, 1.0471975511965974, 1.0471975511965974,
    1.5707963267948966, 1.5707963267948966, 1.5707963267948966, 1.5707963267948966, 0.5235987755982987,
    1.0471975511965974, 1.0471975511965974, 1.5707963267948966, 1.5707963267948966, 1.5707963267948966,
    0.5235987755982987, 1.0471975511965974, 1.0471975511965974, 1.5707963267948966, 1.5707963267948966,
    1.5707963267948966, 1.0471975511965974, 1.5707963267948966, 1.5707963267948966, 2.6179938779914944,
    2.6179938779914944, 2.0943951023931957, 2.0943951023931957, 2.0943951023931957, 2.6179938779914944,
    2.0943951023931957, 2.0943951023931957, 2.6179938779914944, 2.0943951023931957, 2.0943951023931957,
    2.0943951023931957, 0.0, 3.1415926535897931,
]
MATLAB_SOPHE_3_GAMS = [
    0.0, 1.5707963267948966, 0.0, 0.78539816339744817, 1.5707963267948966,
    0.0, 0.5235987755982987, 1.0471975511965976, 1.5707963267948966, 3.1415926535897931,
    3.1415926535897931, 2.3561944901923448, 3.1415926535897931, 2.6179938779914944, 2.0943951023931957,
    -1.5707963267948966, -0.78539816339744817, -1.5707963267948966, -0.5235987755982987, -1.0471975511965976,
    -1.5707963267948966, -2.3561944901923448, -2.6179938779914944, -2.0943951023931957, 0.0,
    1.5707963267948966, 0.0, 0.78539816339744817, 1.5707963267948966, 3.1415926535897931,
    3.1415926535897931, 2.3561944901923448, -1.5707963267948966, -0.78539816339744817, -1.5707963267948966,
    -2.3561944901923448, 0.0, 0.0,
]
MATLAB_STOLL_3_BETS = [
    0.5235987755982987, 0.5235987755982987, 1.0471975511965976, 0.9553166181245093, 1.0471975511965979,
    1.5707963267948966, 1.5707963267948966, 0.5235987755982987, 1.0471975511965976, 0.9553166181245093,
    1.5707963267948966, 1.5707963267948966, 0.5235987755982987, 0.9553166181245093, 1.0471975511965979,
    1.5707963267948966, 1.5707963267948966, 0.9553166181245093, 1.5707963267948966, 1.5707963267948966,
    2.6179938779914944, 2.6179938779914944, 2.0943951023931957, 2.1862760354652839, 2.0943951023931953,
    2.6179938779914944, 2.0943951023931957, 2.1862760354652839, 2.6179938779914944, 2.1862760354652839,
    2.0943951023931953, 2.1862760354652839, 0.0, 3.1415926535897931, 1.5707963267948966,
    1.5707963267948966, 1.5707963267948966, 1.5707963267948966,
]
MATLAB_STOLL_3_GAMS = [
    0.0, 1.5707963267948966, 0.0, 0.78539816339744839, 1.5707963267948966,
    0.52359877559829882, 1.0471975511965979, 3.1415926535897931, 3.1415926535897931, 2.3561944901923448,
    2.6179938779914944, 2.0943951023931957, -1.5707963267948966, -0.78539816339744839, -1.5707963267948966,
    -0.52359877559829882, -1.0471975511965979, -2.3561944901923448, -2.6179938779914944, -2.0943951023931957,
    0.0, 1.5707963267948966, 0.0, 0.78539816339744839, 1.5707963267948966,
    3.1415926535897931, 3.1415926535897931, 2.3561944901923448, -1.5707963267948966, -0.78539816339744839,
    -1.5707963267948966, -2.3561944901923448, 0.0, 0.0, 0.0,
    3.1415926535897931, 1.5707963267948966, 4.7123889803846897,
]
MATLAB_STOLL_3_WEIGHTS = [
    0.026346213727381221, 0.026346213727381225, 0.026346213727381242, 0.029957335000114087, 0.026346213727381225,
    0.026346213727381239, 0.026346213727381225, 0.026346213727381225, 0.026346213727381239, 0.029957335000114084,
    0.026346213727381225, 0.026346213727381242, 0.026346213727381225, 0.029957335000114087, 0.026346213727381228,
    0.026346213727381235, 0.026346213727381228, 0.029957335000114084, 0.026346213727381235, 0.026346213727381242,
    0.026346213727381228, 0.026346213727381239, 0.026346213727381256, 0.029957335000114087, 0.026346213727381249,
    0.026346213727381235, 0.02634621372738126, 0.029957335000114077, 0.026346213727381242, 0.029957335000114087,
    0.026346213727381253, 0.02995733500011408, 0.021338698423656276, 0.021338698423656269, 0.021338698423656273,
    0.021338698423656276, 0.021338698423656263, 0.021338698423656269,
]
# fmt: on


class TestThreeLevels:
    """At `n=3` the two kinds differ in more than their caps: Stoll's averaging gives `bets` of 0.9553, which SOPHE has
    not. The tables are what `grid_trian.m` printed under R2025b; the octant and the caps are read off its loops."""

    def test_the_sophe_grid_is_matlabs_index_by_index(self):
        _, bets, gams, _, _ = grid_trian('sophe', 3, compute_weights=False)
        np.testing.assert_allclose(bets, MATLAB_SOPHE_3_BETS, rtol=0, atol=1e-14)
        np.testing.assert_allclose(gams, MATLAB_SOPHE_3_GAMS, rtol=0, atol=1e-14)

    def test_the_stoll_grid_is_matlabs_index_by_index(self):
        _, bets, gams, _, _ = grid_trian('stoll', 3, compute_weights=False)
        np.testing.assert_allclose(bets, MATLAB_STOLL_3_BETS, rtol=0, atol=1e-14)
        np.testing.assert_allclose(gams, MATLAB_STOLL_3_GAMS, rtol=0, atol=1e-14)

    def test_the_stoll_weights_follow_the_points(self):
        _, _, _, weights, _ = grid_trian('stoll', 3)
        np.testing.assert_allclose(np.ravel(weights), MATLAB_STOLL_3_WEIGHTS, rtol=0, atol=1e-12)

    def test_the_sophe_grid_opens_with_the_octant_in_the_order_of_the_loops(self):
        _, bets, gams, _, _ = grid_trian('sophe', 3, compute_weights=False)

        # The nested loops of grid_trian.m, with the k=0 point that the mask removes left out
        want_bets = [(np.pi / 2) * (k / 3) for k in range(1, 4) for j in range(k + 1)]
        want_gams = [(np.pi / 2) * (j / k) for k in range(1, 4) for j in range(k + 1)]
        np.testing.assert_allclose(bets[:9], want_bets, rtol=0, atol=1e-14)
        np.testing.assert_allclose(gams[:9], want_gams, rtol=0, atol=1e-14)

    @pytest.mark.parametrize(
        'grid_type, caps',
        [
            ('sophe', [[0, 0, 1], [0, 0, -1]]),
            ('stoll', [[0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]]),
        ],
        ids=['sophe', 'stoll'],
    )
    @pytest.mark.parametrize('n', [1, 2, 3, 4])
    def test_a_capped_pole_appears_only_among_the_caps(self, grid_type, caps, n):
        _, bets, gams, _, _ = grid_trian(grid_type, n, compute_weights=False)
        points = np.column_stack([np.sin(bets) * np.cos(gams), np.sin(bets) * np.sin(gams), np.cos(bets)])
        caps = np.array(caps, dtype=float)

        # The caps close the grid, in the order `grid_trian.m` appends them
        np.testing.assert_allclose(points[-len(caps) :], caps, rtol=0, atol=1e-14)

        # The octants' own poles were masked out, so nothing before the caps sits on one
        body = points[: -len(caps)]
        assert not np.any(np.all(np.abs(body[:, None, :] - caps[None, :, :]) < 1e-12, axis=2))
