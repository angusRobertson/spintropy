"""Tests for kernel/pulses/sech_pulse.py.

For one point MATLAB's linspace(-dur/2, dur/2, 1) returns +dur/2, where np.linspace returns -dur/2. The
amplitude and phase are even in time, so only the returned time grid shows the difference.

Coverage: SCOPE31-PARTIAL - this pins the one-point time grid and the ends of a longer one.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import sech_pulse


class TestTimeGrid:
    """The time grid runs from -dur/2 to +dur/2."""

    def test_one_point_is_at_plus_half_the_duration(self):
        _, _, time_grid, _, _ = sech_pulse(1, 672, 5, 10.24e-3, 1)
        np.testing.assert_allclose(time_grid, [0.00512], rtol=1e-14)

    def test_one_point_amplitude_and_phase_are_unchanged(self):
        _, _, _, amps, phis = sech_pulse(1, 672, 5, 10.24e-3, 1)
        np.testing.assert_allclose(amps, [0.064022600735096094], rtol=1e-12)
        np.testing.assert_allclose(phis, [13.742595607373012], rtol=1e-12)

    def test_a_longer_grid_runs_from_minus_to_plus_half_the_duration(self):
        _, _, time_grid, _, _ = sech_pulse(1, 672, 5, 10.24e-3, 5)
        np.testing.assert_allclose(time_grid, [-0.00512, -0.00256, 0.0, 0.00256, 0.00512], rtol=1e-14, atol=1e-18)


class TestAWholeNumberFloatPointCount:
    """MATLAB's validation admits a whole-number double point count, and the output is the integer's exactly."""

    @pytest.mark.parametrize('as_float', [float, np.float64, np.float32])
    def test_the_outputs_equal_the_integer_outputs(self, as_float):
        expected = sech_pulse(1, 672, 5, 1e-3, 100)
        actual = sech_pulse(1, 672, 5, 1e-3, as_float(100))
        for actual_output, expected_output in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(actual_output, expected_output)

    def test_the_failing_call_returns_a_grid_of_that_length(self):
        _, _, time_grid, _, _ = sech_pulse(1, 672, 5, 1e-3, 100.0)
        assert time_grid.shape == (100,)

    def test_a_numpy_integer_still_works(self):
        expected = sech_pulse(1, 672, 5, 1e-3, 100)
        actual = sech_pulse(1, 672, 5, 1e-3, np.int64(100))
        for actual_output, expected_output in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(actual_output, expected_output)

    def test_a_fractional_point_count_is_still_refused(self):
        with pytest.raises(ValueError, match='npts must be a positive integer'):
            sech_pulse(1, 672, 5, 1e-3, 100.5)
