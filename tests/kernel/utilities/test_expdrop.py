"""Tests for kernel/utilities/expdrop.py.

For one point MATLAB's linspace(0, duration, 1) returns duration, so the profile holds the target value `to`
and not the starting value `from`. np.linspace(0, duration, 1) returns 0.

Coverage: SCOPE31-PARTIAL - this pins the one-point profile and the ends of a longer one.
"""

from __future__ import annotations

import numpy as np

from spintropy import expdrop


class TestDropProfile:
    """The profile runs from `from` at time zero to `to` at the end of the duration."""

    def test_one_point_is_the_target_value(self):
        drop = expdrop(1.0, 0.0, 1.0, 1, 10.0)
        np.testing.assert_allclose(drop, [0.0], rtol=0, atol=1e-15)

    def test_one_point_is_not_the_starting_value(self):
        assert abs(expdrop(1.0, 0.0, 1.0, 1, 10.0)[0] - 1.0) > 0.5

    def test_a_longer_profile_runs_from_the_start_to_the_target(self):
        drop = expdrop(1.0, 0.0, 1.0, 11, 10.0)
        np.testing.assert_allclose(drop[0], 1.0, rtol=1e-14)
        np.testing.assert_allclose(drop[-1], 0.0, rtol=0, atol=1e-15)
