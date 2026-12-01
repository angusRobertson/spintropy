"""Tests for kernel/plotting/ft_axis.py.

`ft_axis` returns the frequency axis of a Fourier transform with the right folding for odd and even point counts.
MATLAB's validation tests `mod(npoints,1)~=0`, so a whole-number double is a legal point count there, and the
validation of ft_axis admits a whole-number float for the same reason.

Coverage: SCOPE31-PARTIAL - this pins the axis values, the odd and even folding, the whole-number float point
count and the refusals.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import ft_axis


class TestAxisValues:
    """The axis values the .m's documented behaviour gives."""

    def test_an_odd_count_is_centred_on_the_offset(self):
        np.testing.assert_allclose(ft_axis(0, 1000, 5), [-400, -200, 0, 200, 400], rtol=0, atol=1e-12)

    def test_an_even_count_drops_the_last_point_and_adds_the_offset(self):
        np.testing.assert_allclose(ft_axis(10, 1000, 4), [-490, -240, 10, 260], rtol=0, atol=1e-12)


class TestAWholeNumberFloatPointCount:
    """A whole-number float is the .m's natural point count and gives the integer's axis exactly."""

    @pytest.mark.parametrize('npoints', [3, 4, 5, 6, 101, 256])
    @pytest.mark.parametrize('as_float', [float, np.float64, np.float32])
    def test_the_axis_equals_the_integer_axis(self, npoints, as_float):
        expected = ft_axis(7.5, 1000, npoints)
        actual = ft_axis(7.5, 1000, as_float(npoints))
        np.testing.assert_array_equal(actual, expected)

    def test_the_failing_call_returns_the_documented_axis(self):
        np.testing.assert_allclose(ft_axis(0, 1000, 5.0), [-400, -200, 0, 200, 400], rtol=0, atol=1e-12)

    def test_a_numpy_integer_still_works(self):
        np.testing.assert_array_equal(ft_axis(0, 1000, np.int64(5)), ft_axis(0, 1000, 5))


class TestRefusals:
    """The validation is unchanged."""

    @pytest.mark.parametrize('npoints', [2, 2.5, 0, -4])
    def test_a_bad_point_count_is_refused(self, npoints):
        with pytest.raises(ValueError, match='npoints must be a real integer greater than 2'):
            ft_axis(0, 1000, npoints)

    def test_a_non_positive_sweep_is_refused(self):
        with pytest.raises(ValueError, match='sweep must be a positive real scalar'):
            ft_axis(0, 0, 5)
