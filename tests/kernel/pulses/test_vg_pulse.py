"""Tests for kernel/pulses/vg_pulse.py.

For one point MATLAB's linspace(0, 2*pi, 1) returns 2*pi, so the Fourier series is evaluated at t = 2*pi and
not at t = 0. The cosine terms are the same at both, but the sine terms are about -k*2.4e-16 at 2*pi in
double precision and exactly zero at 0, which separates the two conventions at the level of rounding.

Coverage: SCOPE31-PARTIAL - this pins the one-point waveform at MATLAB's value.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import vg_pulse


class TestOnePointWaveform:
    """The single sample is the series evaluated at t = 2*pi."""

    def test_the_value_matches_matlab(self):
        waveform = vg_pulse('E1000B', 1, 1)
        np.testing.assert_array_equal(waveform, [0.25761059759437127])

    def test_the_length_is_one(self):
        assert np.asarray(vg_pulse('E1000B', 1, 1)).size == 1


class TestAWholeNumberFloatPointCount:
    """MATLAB's validation admits a whole-number double point count, and the output is the integer's exactly."""

    @pytest.mark.parametrize('as_float', [float, np.float64, np.float32])
    def test_the_waveform_equals_the_integer_waveform(self, as_float):
        np.testing.assert_array_equal(vg_pulse('E1000B', as_float(500), 1e-3), vg_pulse('E1000B', 500, 1e-3))

    def test_the_failing_call_returns_a_waveform_of_that_length(self):
        assert np.asarray(vg_pulse('E1000B', 500.0, 1e-3)).size == 500

    def test_a_numpy_integer_still_works(self):
        np.testing.assert_array_equal(vg_pulse('E1000B', np.int64(500), 1e-3), vg_pulse('E1000B', 500, 1e-3))

    def test_a_fractional_point_count_is_still_refused(self):
        with pytest.raises(ValueError, match='npoints must be a finite positive real integer'):
            vg_pulse('E1000B', 500.5, 1e-3)
