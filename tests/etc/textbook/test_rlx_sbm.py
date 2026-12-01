"""Tests for etc/textbook/rlx_sbm.py.

The expected values are MATLAB R2025b's, from running `rlx_sbm.m` on the same
inputs:

    [r1,r2]=rlx_sbm(9.4,'1H',5.0,50000,0.5,2.0023,1e-9,1e-9,1e-9)
    [r1,r2]=rlx_sbm(9.4,'1H',5.0,5e9,0.5,2.0023,1e-9,1e-9,1e-9)

The load-bearing case is an integer `a_iso`. MATLAB squares a double, and numpy
squares an `np.int32` or `np.int64` in its own fixed width, where it wraps with
no warning, so the contact rates would come back negative. MATLAB given its own
`int32(50000)` saturates and rounds, and returns `r1=[918 0]`; the function
answers as MATLAB does for the double that the same digits spell.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import rlx_sbm

# rlx_sbm(9.4,'1H',5.0,50000,0.5,2.0023,1e-9,1e-9,1e-9), MATLAB R2025b
MATLAB_R1 = np.array([917.93135469642186, 4.5765023114608906e-07])
MATLAB_R2 = np.array([2038.3723165512918, 0.62500022882511563])

# The same call with a_iso=5e9, MATLAB R2025b
MATLAB_R1_LARGE = np.array([917.93135469642186, 4576.5023114608903])
MATLAB_R2_LARGE = np.array([2038.3723165512918, 6250002288.2511568])


def _rates(a_iso=50000.0, e_spin=0.5):
    """The rates at the fixed field, nucleus, distance and correlation times."""

    return rlx_sbm(9.4, '1H', 5.0, a_iso, e_spin, 2.0023, 1e-9, 1e-9, 1e-9)


class TestAgainstMatlab:
    """The rates on double input, which no dtype handling may move."""

    def test_float_input_matches_matlab(self):
        r1, r2 = _rates()
        np.testing.assert_allclose(r1, MATLAB_R1, rtol=1e-13, atol=0)
        np.testing.assert_allclose(r2, MATLAB_R2, rtol=1e-13, atol=0)

    def test_large_float_input_matches_matlab(self):
        r1, r2 = _rates(a_iso=5e9)
        np.testing.assert_allclose(r1, MATLAB_R1_LARGE, rtol=1e-13, atol=0)
        np.testing.assert_allclose(r2, MATLAB_R2_LARGE, rtol=1e-13, atol=0)


class TestAnIntegerIsADouble:
    """An integer argument gives exactly what the double of the same value gives."""

    @pytest.mark.parametrize('a_iso', [50000, np.int32(50000), np.int64(50000), np.uint16(50000)])
    def test_a_coupling_that_wraps_when_squared_in_its_own_width(self, a_iso):
        r1, r2 = _rates(a_iso=a_iso)
        r1_float, r2_float = _rates(a_iso=50000.0)

        np.testing.assert_array_equal(r1, r1_float)
        np.testing.assert_array_equal(r2, r2_float)
        assert r1[1] > 0 and r2[1] > 0

    def test_a_sixty_four_bit_coupling_that_wraps(self):
        r1, r2 = _rates(a_iso=np.int64(5_000_000_000))

        np.testing.assert_allclose(r1, MATLAB_R1_LARGE, rtol=1e-13, atol=0)
        np.testing.assert_allclose(r2, MATLAB_R2_LARGE, rtol=1e-13, atol=0)

    def test_a_spin_quantum_number_that_wraps(self):
        r1, r2 = _rates(e_spin=np.uint8(16))
        r1_float, r2_float = _rates(e_spin=16.0)

        np.testing.assert_array_equal(r1, r1_float)
        np.testing.assert_array_equal(r2, r2_float)

    def test_the_mechanisms_stay_apart(self):
        """The dipolar rate does not involve the coupling, so only the contact rate changes."""

        r1_small, r2_small = _rates(a_iso=np.int32(1))
        r1_large, r2_large = _rates(a_iso=np.int32(50000))

        assert r1_small[0] == r1_large[0] and r2_small[0] == r2_large[0]
        assert r1_large[1] == pytest.approx(r1_small[1] * 2.5e9, rel=1e-13)
        assert r2_large[1] == pytest.approx(r2_small[1] * 2.5e9, rel=1e-13)


class TestGrumble:
    """Upstream's clauses, spot-checked."""

    def test_a_bool_is_not_numeric(self):
        with pytest.raises(ValueError, match='B0 must be a positive real finite scalar.'):
            rlx_sbm(True, '1H', 5.0, 50000.0, 0.5, 2.0023, 1e-9, 1e-9, 1e-9)

    def test_a_complex_coupling_is_refused(self):
        with pytest.raises(ValueError, match='a_iso must be a real finite scalar.'):
            _rates(a_iso=1 + 1j)

    def test_a_fractional_spin_is_refused(self):
        with pytest.raises(ValueError, match='e_spin must be a positive integer or half-integer scalar.'):
            _rates(e_spin=0.3)

    def test_an_unknown_isotope_is_refused_from_the_grumble(self):
        with pytest.raises(ValueError, match='unknown isotope'):
            rlx_sbm(9.4, '3Q', 5.0, 50000.0, 0.5, 2.0023, 1e-9, 1e-9, 1e-9)
