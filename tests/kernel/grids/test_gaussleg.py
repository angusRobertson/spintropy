"""Tests for kernel/grids/gaussleg.py: a whole-number float n is a point count.

MATLAB has one numeric class, so `gaussleg(3.5, 20, 3.0)` is `gaussleg(3.5, 20, 3)`, and returns the four-point rule.
The validation accepts the whole-number float for that reason, and the body uses n as a linspace count and an array
extent.

Coverage: SCOPE31-PARTIAL - this pins the whole-number float order and the exactness of the rule it returns.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import gaussleg


class TestAWholeNumberFloatOrder:
    """`n=3.0` is `n=3`."""

    @pytest.mark.parametrize('order', [1, 2, 3, 10, 40])
    def test_the_float_order_gives_the_integer_orders_rule(self, order):
        nodes_float, weights_float = gaussleg(3.5, 20, float(order))
        nodes_int, weights_int = gaussleg(3.5, 20, order)
        np.testing.assert_array_equal(nodes_float, nodes_int)
        np.testing.assert_array_equal(weights_float, weights_int)

    def test_the_rule_has_n_plus_one_points(self):
        nodes, weights = gaussleg(3.5, 20, 3.0)
        assert nodes.shape == (4,)
        assert weights.shape == (4,)

    def test_numpy_integers_and_floats_still_work(self):
        want_nodes, want_weights = gaussleg(3.5, 20, 3)
        for order in (np.int64(3), np.float64(3.0)):
            nodes, weights = gaussleg(3.5, 20, order)
            np.testing.assert_array_equal(nodes, want_nodes)
            np.testing.assert_array_equal(weights, want_weights)


class TestTheRuleIsStillExact:
    """An identity that holds independently of the code under test: n+1 Gauss points integrate degree 2n+1 exactly."""

    def test_degree_seven_on_the_four_point_rule(self):
        nodes, weights = gaussleg(3.5, 20, 3.0)
        want = (20.0**8 - 3.5**8) / 8.0
        assert np.sum(weights * nodes**7) == pytest.approx(want, rel=1e-12)

    def test_the_weights_sum_to_the_interval_length(self):
        _, weights = gaussleg(-2.0, 5.0, 6.0)
        assert np.sum(weights) == pytest.approx(7.0, rel=1e-13)
