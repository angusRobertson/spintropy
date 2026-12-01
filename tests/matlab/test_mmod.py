"""Parity tests for matlab/mmod.py.

MATLAB's ``mod`` documentation says that ``mod`` "attempts to compensate for floating-point round-off effects to
produce exact integer results when possible"; ``np.mod`` returns whatever the division left, which can be a whole
divisor away. Every expected value below is what R2025b printed, by ``num2hex``, for the same two doubles, so the
comparisons are exact.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from spintropy.matlab.mmod import mmod

TWO_PI = 2 * np.pi
BAND_EDGE = float.fromhex('0x1.921fb54442d17p+2')

# fmt: off
# x, y, mod(x,y) as R2025b printed them: every row where np.mod gives another answer
WHERE_NUMPY_DIFFERS = [
    ( BAND_EDGE,                      TWO_PI, 0.0),
    (-BAND_EDGE,                      TWO_PI, 0.0),
    (-18.849555921538755,             TWO_PI, 0.0),
    (-18.849555921538762,             TWO_PI, 0.0),
    (-12.566370614359176,             TWO_PI, 0.0),
    (-6.283185307179588,              TWO_PI, 0.0),
    ( 6.283185307179588,              TWO_PI, 0.0),
    ( 12.566370614359176,             TWO_PI, 0.0),
    ( 18.849555921538755,             TWO_PI, 0.0),
    ( 18.849555921538762,             TWO_PI, 0.0),
    (-0.3,                            0.1,    0.0),
    (-0.30000000000000004,            0.1,    0.0),
    (-0.20000000000000007,            0.1,    0.0),
    (-0.10000000000000003,            0.1,    0.0),
    ( 0.10000000000000003,            0.1,    0.0),
    ( 0.20000000000000007,            0.1,    0.0),
    ( 0.3,                            0.1,    0.0),
    ( 0.30000000000000004,            0.1,    0.0),
    (-0.9999999999999998,             1 / 3,  0.0),
    (-1.0,                            1 / 3,  0.0),
    (-0.6666666666666667,             1 / 3,  0.0),
    (-0.33333333333333337,            1 / 3,  0.0),
    ( 0.33333333333333337,            1 / 3,  0.0),
    ( 0.6666666666666667,             1 / 3,  0.0),
    ( 0.9999999999999998,             1 / 3,  0.0),
    ( 1.0,                            1 / 3,  0.0),
    (-5.000000000000001,              2.5,    0.0),
    (-2.5000000000000004,             2.5,    0.0),
    ( 2.5000000000000004,             2.5,    0.0),
    ( 5.000000000000001,              2.5,    0.0),
]

# x, y, mod(x,y) as R2025b printed them: rows where the two agree, just outside the band and far from it
WHERE_NUMPY_AGREES = [
    (-6.283185307179582,              TWO_PI, 4.440892098500626e-15),
    (-6.283185307179584,              TWO_PI, 2.6645352591003757e-15),
    (-6.2831853071795845,             TWO_PI, 1.7763568394002505e-15),
    (-6.283185307179586,              TWO_PI, 0.0),
    (-6.283185307179589,              TWO_PI, 6.283185307179584),
    (-6.283185307179591,              TWO_PI, 6.283185307179582),
    ( 6.283185307179582,              TWO_PI, 6.283185307179582),
    ( 6.283185307179584,              TWO_PI, 6.283185307179584),
    ( 6.2831853071795845,             TWO_PI, 6.2831853071795845),
    ( 6.283185307179586,              TWO_PI, 0.0),
    ( 6.283185307179589,              TWO_PI, 2.6645352591003757e-15),
    ( 6.283185307179591,              TWO_PI, 4.440892098500626e-15),
    (-1e-20,                          TWO_PI, 6.283185307179586),
    ( 1e-20,                          TWO_PI, 1e-20),
    ( 0.5,                            TWO_PI, 0.5),
    (-0.5,                            TWO_PI, 5.783185307179586),
    ( 3.141592653589793,              TWO_PI, 3.141592653589793),
    (-3.141592653589793,              TWO_PI, 3.141592653589793),
    ( 7.0,                            TWO_PI, 0.7168146928204138),
    (-7.0,                            TWO_PI, 5.5663706143591725),
    ( 1000000.0,                      TWO_PI, 5.925621140132833),
    (-1000000.0,                      TWO_PI, 0.3575641670467533),
    # Integer divisors, with the quotient on and just off a whole number: R2025b's remainders are np.mod's
    ( 0.9999999999999998,             1.0,    0.9999999999999998),
    ( 1.0,                            1.0,    0.0),
    ( 1.0000000000000002,             1.0,    2.220446049250313e-16),
    ( 6.999999999999998,              7.0,    6.999999999999998),
    ( 7.0,                            7.0,    0.0),
    ( 7.000000000000002,              7.0,    1.7763568394002505e-15),
]
# fmt: on


class TestItReturnsWhatMatlabReturns:
    @pytest.mark.parametrize(('x', 'y', 'expected'), WHERE_NUMPY_DIFFERS)
    def test_where_numpy_differs(self, x, y, expected):
        assert np.mod(x, y) != expected
        assert mmod(x, y) == expected

    @pytest.mark.parametrize(('x', 'y', 'expected'), WHERE_NUMPY_AGREES)
    def test_where_numpy_agrees(self, x, y, expected):
        assert np.mod(x, y) == expected
        assert mmod(x, y) == expected

    # fmt: off
    # A quotient past 2^52, or too large to hold: R2025b printed 0 for all of them
    HUGE_QUOTIENT = [
        ( 1e308,            1e-10),
        (-1e308,            1e-10),
        ( 1e308,            0.1),
        (-1e308,            0.1),
        ( 1e300,            0.1),
        (-1e300,            0.1),
        ( 1e20,             0.1),
        (-1e20,             0.1),
        ( 1e16,             0.1),
        ( 9007199254740992, 0.1),
        ( 1e308,            2.5),
    ]
    # fmt: on

    @pytest.mark.parametrize(('x', 'y'), HUGE_QUOTIENT)
    def test_a_huge_quotient_gives_zero_with_no_warning(self, x, y):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            assert mmod(float(x), y) == 0.0

    @pytest.mark.parametrize(
        ('x', 'y', 'expected'),
        [(1e-320, 0.1, 1e-320), (-1e-320, 0.1, 0.1), (1e-320, TWO_PI, 1e-320)],
        ids=['positive-below-the-divisor', 'negative-below-the-divisor', 'subnormal-of-a-turn'],
    )
    def test_a_subnormal_dividend_keeps_its_remainder(self, x, y, expected):
        """R2025b printed each of these remainders, and none is zeroed."""
        assert mmod(x, y) == expected

    def test_a_minus_zero_gives_plus_zero(self):
        """R2025b: mod(-0, 2*pi) has hex 0000000000000000."""
        assert np.signbit(mmod(-0.0, TWO_PI)) == np.False_
        assert mmod(-0.0, TWO_PI) == 0.0


class TestShapes:
    def test_a_scalar_comes_back_a_scalar(self):
        """A caller that used np.mod on a scalar gets the same type back."""
        assert isinstance(mmod(0.5, TWO_PI), np.float64)
        assert isinstance(mmod(BAND_EDGE, TWO_PI), np.float64)
        assert isinstance(mmod(np.float64(0.5), TWO_PI), np.float64)
        assert isinstance(mmod(5.0, 2), np.float64)

    @pytest.mark.parametrize('shape', [(2, 3), (0, 3), (6,), (0,)])
    def test_an_array_keeps_its_shape(self, shape):
        """R2025b: size(mod(zeros(2,3),2*pi)) is [2 3], and size(mod(zeros(0,3),2*pi)) is [0 3]."""
        x = np.zeros(shape)
        result = mmod(x, TWO_PI)
        assert isinstance(result, np.ndarray)
        assert result.shape == shape

    def test_an_array_is_element_by_element(self):
        x = np.array([[BAND_EDGE, -BAND_EDGE], [0.5, -0.5]])
        np.testing.assert_array_equal(mmod(x, TWO_PI), [[0.0, 0.0], [0.5, 5.783185307179586]])

    def test_the_result_is_a_new_array(self):
        """euler_sup writes into what it gets back: the dividend must not change."""
        x = np.array([0.5, 1.5])
        result = mmod(x, TWO_PI)
        result[0] = 7.0
        assert x[0] == 0.5


class TestClasses:
    """The class follows either single operand, as R2025b printed."""

    def test_single_dividend(self):
        result = mmod(np.float32(0.3), TWO_PI)
        assert result.dtype == np.float32
        assert result == np.float32(0.3)

    def test_single_divisor(self):
        result = mmod(0.3, np.float32(TWO_PI))
        assert result.dtype == np.float32
        assert result == np.float32(0.3)

    def test_both_single_in_the_band_of_single(self):
        """R2025b: mod(single(2*pi)*(1+eps('single')), single(2*pi)) is exactly single 0."""
        y = np.float32(TWO_PI)
        x = np.float32(y * (1 + np.finfo(np.float32).eps))
        result = mmod(x, y)
        assert result.dtype == np.float32
        assert result == 0.0
        assert np.mod(x, y) != 0.0

    def test_an_integer_array_is_computed_in_double(self):
        result = mmod(np.array([7, 8]), 2.5)
        assert result.dtype == np.float64
        np.testing.assert_array_equal(result, [2.0, 0.5])


class TestGrumble:
    @pytest.mark.parametrize(
        'x',
        [[1.0, 2.0], (1.0,), None, 'text', True, np.bool_(True), np.array([True]), 1 + 0j, np.array([1 + 0j])],
        ids=['list', 'tuple', 'none', 'text', 'bool', 'numpy-bool', 'bool-array', 'complex', 'complex-array'],
    )
    def test_a_dividend_that_is_not_real_numeric_is_refused(self, x):
        with pytest.raises(ValueError, match='x must be a real number or a real numeric array'):
            mmod(x, TWO_PI)

    @pytest.mark.parametrize('x', [np.nan, np.inf, -np.inf, np.array([0.0, np.nan])])
    def test_a_non_finite_dividend_is_refused(self, x):
        """R2025b answers NaN to mod(Inf,2) and mod(NaN,2): that branch is not transcribed."""
        with pytest.raises(ValueError, match='x must not contain NaN or Inf'):
            mmod(x, TWO_PI)

    @pytest.mark.parametrize(
        'y',
        [[TWO_PI], np.array([TWO_PI]), None, True, 1 + 0j],
        ids=['list', 'array', 'none', 'bool', 'complex'],
    )
    def test_a_divisor_that_is_not_a_real_scalar_is_refused(self, y):
        with pytest.raises(ValueError, match='y must be a real scalar'):
            mmod(1.0, y)

    @pytest.mark.parametrize('y', [0, 0.0, -TWO_PI, np.inf, np.nan])
    def test_a_divisor_that_is_not_positive_and_finite_is_refused(self, y):
        """R2025b answers these too: mod(1,0) is 1, mod(1,-2*pi) is -5.28..., mod(-1,Inf) is Inf, mod(1,NaN) is NaN."""
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            with pytest.raises(ValueError, match='y must be positive and finite'):
                mmod(1.0, y)
