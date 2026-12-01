"""Tests for kernel/pulses/pmlg5.py.

`pmlg5` returns the phase of the n-th pulse of the five-pulse PMLG sequence, cycling with period 20. MATLAB's
validation tests `mod(n,1)~=0`, so a whole-number double is a legal pulse number there, and `pmlg5`'s validation
admits a whole-number float for the same reason.

Coverage: SCOPE31-PARTIAL - this pins the phase table at its ends, the period, the whole-number float pulse number
and the refusals.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import pmlg5


class TestPhases:
    """Phases in degrees from the sequence table, returned in radians."""

    def test_the_first_pulse(self):
        assert pmlg5(1) == (np.pi / 180.0) * 339.22

    def test_the_third_pulse(self):
        assert pmlg5(3) == (np.pi / 180.0) * 256.08

    def test_the_sequence_repeats_with_period_twenty(self):
        assert pmlg5(21) == pmlg5(1)
        assert pmlg5(60) == pmlg5(20)


class TestAWholeNumberFloatPulseNumber:
    """A whole-number float is the .m's natural pulse number and gives the integer's phase exactly."""

    @pytest.mark.parametrize('n', [1, 3, 20, 21, 45])
    @pytest.mark.parametrize('as_float', [float, np.float64, np.float32])
    def test_the_phase_equals_the_integer_phase(self, n, as_float):
        assert pmlg5(as_float(n)) == pmlg5(n)

    def test_the_failing_call_returns_the_tabulated_phase(self):
        assert pmlg5(3.0) == (np.pi / 180.0) * 256.08

    def test_a_numpy_integer_still_works(self):
        assert pmlg5(np.int64(3)) == pmlg5(3)


class TestRefusals:
    """A pulse number that is not a positive whole number is refused."""

    @pytest.mark.parametrize('n', [0, -1, 2.5])
    def test_a_bad_pulse_number_is_refused(self, n):
        with pytest.raises(ValueError, match='n must be a positive integer scalar'):
            pmlg5(n)
