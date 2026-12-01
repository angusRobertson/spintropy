"""Tests for kernel/pulses/pulse_shape.py.

`pulse_shape` returns the amplitude envelope of a named pulse. MATLAB's validation tests `mod(npoints,1)~=0`, so a
whole-number double is a legal point count there, and `pulse_shape`'s validation admits a whole-number float for
the same reason.

Coverage: SCOPE31-PARTIAL - this pins the envelope lengths and ends, the whole-number float point count and the
refusals.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import pulse_shape

NAMES = ('gaussian', 'sinc5', 'sinc3', 'rectangular')


class TestEnvelopes:
    """The envelopes at their ends."""

    @pytest.mark.parametrize('name', NAMES)
    def test_the_length_is_the_point_count(self, name):
        assert pulse_shape(name, 64).shape == (64,)

    def test_the_rectangular_envelope_is_ones(self):
        np.testing.assert_array_equal(pulse_shape('rectangular', 5), np.ones(5))

    def test_the_gaussian_peaks_at_the_centre(self):
        waveform = pulse_shape('gaussian', 5)
        assert waveform[2] == np.max(waveform)


class TestAWholeNumberFloatPointCount:
    """A whole-number float is the .m's natural point count and gives the integer's envelope exactly."""

    @pytest.mark.parametrize('name', NAMES)
    @pytest.mark.parametrize('as_float', [float, np.float64, np.float32])
    def test_the_envelope_equals_the_integer_envelope(self, name, as_float):
        np.testing.assert_array_equal(pulse_shape(name, as_float(64)), pulse_shape(name, 64))

    def test_the_failing_call_returns_the_envelope(self):
        assert pulse_shape('gaussian', 64.0).shape == (64,)

    def test_a_numpy_integer_still_works(self):
        np.testing.assert_array_equal(pulse_shape('sinc5', np.int64(64)), pulse_shape('sinc5', 64))


class TestRefusals:
    """A point count that is not a positive whole number is refused, and so is an unknown pulse name."""

    @pytest.mark.parametrize('npoints', [0, -3, 2.5])
    def test_a_bad_point_count_is_refused(self, npoints):
        with pytest.raises(ValueError, match='npoints parameter must be a positive real integer'):
            pulse_shape('gaussian', npoints)

    def test_an_unknown_name_is_refused(self):
        with pytest.raises(ValueError, match='unknown pulse name'):
            pulse_shape('triangle', 8)
