"""Tests for kernel/plotting/zoom_3d.py.

A 1 x N x M density is three-dimensional in MATLAB. For its singleton axis MATLAB's linspace(lo, hi, 1) returns
hi, so both extents on that axis are hi. np.linspace returns lo.

Coverage: SCOPE31-PARTIAL - this pins the singleton axis and one ordinary zoom.
"""

from __future__ import annotations

import numpy as np

from spintropy import zoom_3d


class TestExtents:
    """The returned extents are the axis ticks of the first and last retained planes."""

    def test_a_singleton_axis_reports_its_upper_extent_twice(self):
        density, ext = zoom_3d(np.ones((1, 4, 4)), [0, 9, 10, 19, -5, 4], [0, 1, 0, 1, 0, 1])
        assert density.shape == (1, 4, 4)
        assert list(ext) == [9.0, 9.0, 10.0, 19.0, -5.0, 4.0]

    def test_a_full_range_zoom_keeps_the_extents(self):
        density, ext = zoom_3d(np.ones((4, 4, 4)), [0, 9, 10, 19, -5, 4], [0, 1, 0, 1, 0, 1])
        assert density.shape == (4, 4, 4)
        np.testing.assert_allclose(ext, [0, 9, 10, 19, -5, 4], rtol=1e-14)


class TestTheReturnedCube:
    """MATLAB's range indexing gives a new array, so the cube and the density never share memory."""

    def test_a_write_into_the_cube_does_not_reach_the_density(self):
        density = np.arange(1000.0).reshape(10, 10, 10)
        zoomed, _ = zoom_3d(density, [0, 9, 0, 9, 0, 9], [0, 1, 0, 1, 0, 1])
        zoomed[0, 0, 0] = -1.0
        assert density[0, 0, 0] == 0.0

    def test_the_values_are_those_of_the_slice(self):
        density = np.arange(1000.0).reshape(10, 10, 10)
        zoomed, _ = zoom_3d(density, [0, 9, 0, 9, 0, 9], [0, 0.5, 0, 0.5, 0, 0.5])
        np.testing.assert_array_equal(zoomed, density[:5, :5, :5])

    def test_a_later_write_into_the_density_does_not_reach_the_cube(self):
        density = np.arange(1000.0).reshape(10, 10, 10)
        zoomed, _ = zoom_3d(density, [0, 9, 0, 9, 0, 9], [0, 0.5, 0, 0.5, 0, 0.5])
        density[:] = -1.0
        assert not np.shares_memory(zoomed, density)
        assert zoomed[0, 0, 0] == 0.0
