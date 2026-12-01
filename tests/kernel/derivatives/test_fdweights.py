"""Tests for kernel/derivatives/fdweights.py: a whole-number float order is an array extent.

A MATLAB number literal is a double, so `fdweights(0, [-1 0 1], 2.0)` is `fdweights(0, [-1 0 1], 2)`.
The validation accepts the whole-number float for that reason, and the body converts it to int before it
sizes an array and a slice with it.

Coverage: SCOPE31-PARTIAL - this pins the whole-number float order, here and through fdvec and fdmat.
"""

from __future__ import annotations

import numpy as np

from spintropy import fdmat, fdvec, fdweights

GRID = np.array([-1.0, 0.0, 1.0])

# Rows are derivative orders 0, 1 and 2, at the target point 0 of the three-point grid
THREE_POINT_WEIGHTS = np.array([[0.0, 1.0, 0.0], [-0.5, 0.0, 0.5], [1.0, -2.0, 1.0]])


class TestAWholeNumberFloatOrder:
    """`max_order=2.0` is `max_order=2`."""

    def test_the_three_point_weights(self):
        np.testing.assert_allclose(fdweights(0, GRID, 2.0), THREE_POINT_WEIGHTS, rtol=0, atol=1e-15)

    def test_the_float_order_gives_the_integer_orders_array(self):
        np.testing.assert_array_equal(fdweights(0, GRID, 2.0), fdweights(0, GRID, 2))

    def test_a_longer_stencil(self):
        grid = np.arange(-3.0, 4.0)
        np.testing.assert_array_equal(fdweights(0.0, grid, 4.0), fdweights(0.0, grid, 4))

    def test_numpy_integers_and_zero_dimensional_arrays_still_work(self):
        want = fdweights(0, GRID, 2)
        np.testing.assert_array_equal(fdweights(0, GRID, np.int64(2)), want)
        np.testing.assert_array_equal(fdweights(0, GRID, np.array(2)), want)
        np.testing.assert_array_equal(fdweights(0, GRID, np.float64(2.0)), want)

    def test_the_array_extent_is_unchanged(self):
        assert fdweights(0, GRID, 2.0).shape == (3, 3)


class TestAFloatOrderReachesItThroughItsCallers:
    """fdvec and fdmat pass their order straight in."""

    def test_through_fdvec(self):
        ramp = np.arange(10.0)
        np.testing.assert_array_equal(fdvec(ramp, 5, 1.0), fdvec(ramp, 5, 1))

    def test_through_fdmat(self):
        assert (fdmat(8, 5, 2.0) != fdmat(8, 5, 2)).nnz == 0
