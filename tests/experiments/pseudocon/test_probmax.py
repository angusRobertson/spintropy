"""Tests for experiments/pseudocon/probmax.py.

Two MATLAB behaviours are pinned. The first is linspace(a, b, 1) returning b, which fixes the coordinate on
a singleton axis. The second is max(probden(:)): the first maximum in column-major order, NaN ignored, and,
measured in MATLAB R2025b, index 1 when every element is NaN.

Coverage: SCOPE31-PARTIAL - this pins those cases and one ordinary maximum.
"""

from __future__ import annotations

import numpy as np

from spintropy import probmax

UNIT_CUBE = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]


class TestSingletonAxis:
    """A 1 x 4 x 4 density is three-dimensional, and its x axis has one point."""

    def test_the_singleton_axis_reports_the_upper_extent(self):
        probden = np.zeros((1, 4, 4))
        probden[0, 1, 2] = 2.0
        x, y, z = probmax(probden, UNIT_CUBE)
        assert (x, y, z) == (1.0, 1.0 / 3.0, 2.0 / 3.0)

    def test_the_singleton_y_and_z_axes_report_the_upper_extent(self):
        probden = np.zeros((4, 1, 1))
        probden[3, 0, 0] = 1.0
        assert probmax(probden, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]) == (1.0, 3.0, 5.0)


class TestMaximumSelection:
    """The maximum is chosen as MATLAB's max over probden(:) chooses it."""

    def test_an_ordinary_maximum(self):
        probden = np.zeros((2, 2, 2))
        probden[1, 0, 1] = 3.0
        assert probmax(probden, UNIT_CUBE) == (1.0, 0.0, 1.0)

    def test_a_tie_goes_to_the_first_element_in_column_major_order(self):
        probden = np.zeros((2, 2, 2))
        probden[1, 0, 0] = 1.0
        probden[0, 1, 0] = 1.0
        assert probmax(probden, UNIT_CUBE) == (1.0, 0.0, 0.0)

    def test_nan_is_ignored(self):
        probden = np.zeros((2, 2, 2))
        probden[1, 1, 1] = 5.0
        probden[0, 0, 1] = np.nan
        assert probmax(probden, UNIT_CUBE) == (1.0, 1.0, 1.0)

    def test_an_all_nan_density_returns_the_first_element(self):
        assert probmax(np.full((2, 2, 2), np.nan), UNIT_CUBE) == (0.0, 0.0, 0.0)


class TestAgainstMatlabOnACuboid:
    """Outputs of probmax.m in R2025b, on axes of different lengths and ranges, where a C-order slip cannot hide."""

    RANGES = [0.0, 2.0, 10.0, 11.0, -3.0, 3.0]

    def test_a_three_way_tie(self):
        probden = np.zeros((3, 2, 4))
        probden[2, 0, 1] = 7.0
        probden[0, 1, 1] = 7.0
        probden[1, 0, 3] = 7.0
        assert probmax(probden, self.RANGES) == (2.0, 10.0, -1.0)

    def test_infinity_beats_a_finite_value_and_nan_is_skipped(self):
        probden = np.zeros((3, 2, 4))
        probden[2, 0, 1] = np.nan
        probden[0, 1, 2] = np.inf
        probden[1, 0, 3] = 6.0
        assert probmax(probden, self.RANGES) == (0.0, 11.0, 1.0)


class TestNanIsIgnoredWhateverTheOtherValues:
    """probmax.m in R2025b takes the second element here: the NaN is not a candidate, even beside -Inf."""

    def test_nan_ahead_of_negative_infinity(self):
        probden = np.full((2, 2, 2), -np.inf)
        probden[0, 0, 0] = np.nan
        assert probmax(probden, UNIT_CUBE) == (1.0, 0.0, 0.0)
