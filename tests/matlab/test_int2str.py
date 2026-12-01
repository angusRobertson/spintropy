"""Tests for src/spintropy/matlab/int2str.py.

Every expectation marked "MATLAB R2025b" was MEASURED, not derived from
reading int2str.m.

There is no int2str.m in Spinach -- it is a MATLAB builtin -- so this file has
no upstream oracle to mirror and the MATLAB interpreter itself is the oracle.

num2str delegates its whole-number branch here, so the array-padding rules are
exercised from both sides; tests/matlab/test_num2str.py carries the ones that
reach this module through num2str.

Coverage: FULL for the branches this module implements.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pytest

from spintropy import int2str


class TestScalar:
    """int2str(x) on a real scalar, which takes no field width at all."""

    @pytest.mark.parametrize(
        ('value', 'expected'),
        [(2.5, '3'), (-2.5, '-3'), (7, '7'), (-7, '-7'), (1e6, '1000000'), (2.0, '2')],
    )
    def test_rounds_halves_away_from_zero(self, value, expected):
        """MATLAB R2025b measured int2str(2.5)='3' and int2str(-2.5)='-3'.

        Python's round() and format() both round halves to EVEN, which would
        give '2' and '-2'. Every console line printing a rounded half would
        differ from MATLAB by one.
        """
        assert int2str(value) == expected

    @pytest.mark.parametrize(
        ('value', 'expected'),
        [(np.nan, 'NaN'), (np.inf, 'Inf'), (-np.inf, '-Inf')],
    )
    def test_non_finite_takes_matlabs_spelling(self, value, expected):
        """C's %.0f prints 'nan'/'inf'; MATLAB's sprintf prints 'NaN'/'Inf'."""
        assert int2str(value) == expected

    def test_negative_zero_is_cleared(self):
        """A negative zero prints as '0', whether it was given or rounding left it."""
        assert int2str(-0.4) == '0'
        assert int2str(-0.0) == '0'

    def test_numpy_scalars_and_size_one_arrays(self):
        """MATLAB isscalar is numel(x)==1, so a 1x1 array is a scalar there."""
        assert int2str(np.int64(42)) == '42'
        assert int2str(np.array([7])) == '7'


class TestArray:
    """An array sizes ONE field from the largest magnitude and right-justifies in it."""

    @pytest.mark.parametrize(
        ('values', 'expected'),
        [
            ([1, -2, 3], '1 -2  3'),
            ([10, 200, 3000], '10   200  3000'),
            ([0, 0, 0], '0  0  0'),
        ],
    )
    def test_matches_matlab(self, values, expected):
        """MATLAB R2025b measured, character for character including the padding."""
        assert int2str(values) == expected

    def test_width_comes_from_the_largest_magnitude(self):
        """floor(log10(max|x|)) + 3, so one big element widens every field."""
        assert int2str([1, 3]) == '1  3'
        assert int2str([1, 3000]) == '1  3000'

    def test_a_zero_only_array_gets_the_literal_width_three(self):
        """An all-zero array gets the literal width three rather than a width from log10(0)."""
        assert int2str([0, 0]) == '0  0'

    def test_non_finite_sizes_the_field_as_a_three_digit_number(self):
        """A non-finite element widens every field, the finite ones included.

        MATLAB R2025b prints int2str([1 NaN 3]) as '1  NaN    3', where
        int2str([1 3]) is '1  3'.
        """
        assert int2str([1, np.nan, 3]) == '1  NaN    3'

    def test_rounding_is_elementwise_and_away_from_zero(self):
        assert int2str([2.5, -2.5, 0.5]) == '3 -3  1'

    def test_empty_is_an_empty_string(self):
        assert int2str([]) == ''
        assert int2str(np.array([])) == ''


class TestRefusals:
    def test_two_dimensional_is_refused(self):
        with pytest.raises(ValueError, match='one-dimensional'):
            int2str([[1, 2], [3, 4]])

    def test_non_numeric_is_refused(self):
        with pytest.raises(ValueError, match='numeric'):
            int2str({'not': 'a number'})

    def test_complex_takes_the_real_part(self):
        """A complex value prints its real part, rounded."""
        assert int2str(3.4 + 99j) == '3'


class TestExactRounding:
    """MATLAB's round is exact; a sum with 0.5 is itself rounded in floating point and is not."""

    def test_the_largest_double_below_a_half_rounds_to_zero(self):
        assert int2str(0.49999999999999994) == '0'
        assert int2str(-0.49999999999999994) == '0'

    @pytest.mark.parametrize('value', [4503599627370497.0, 4503599627370499.0, -4503599627370497.0])
    def test_an_odd_integer_valued_double_near_two_to_the_52_is_itself(self, value):
        assert int2str(value) == '%d' % value

    def test_an_array_rounds_the_same_way(self):
        assert int2str(np.array([0.49999999999999994, 2.5])).split() == ['0', '3']

    @pytest.mark.parametrize(('value', 'expected'), [(0.5, '1'), (1.5, '2'), (2.5, '3'), (-0.5, '-1'), (-2.5, '-3')])
    def test_exact_halves_still_go_away_from_zero(self, value, expected):
        assert int2str(value) == expected

    @pytest.mark.parametrize(
        ('value', 'expected'),
        [
            (0.49999999999999994, '0'),
            (4503599627370497.0, '4503599627370497'),
            (2.5, '3'),
            (-2.5, '-3'),
            (1.5, '2'),
            (-0.5, '-1'),
            (-0.2, '0'),
            (0.5, '1'),
            (np.nan, 'NaN'),
            (np.array([0.5, 1.5, 2.5, -2.5]), '1  2  3 -3'),
            (np.array([np.inf, 1.0]), 'Inf    1'),
        ],
    )
    def test_matches_what_matlab_printed(self, value, expected):
        """MATLAB R2025b printed each of these."""
        assert int2str(value) == expected

    @pytest.mark.parametrize('scale', [1.0, 1e3, 2.0**40, 2.0**51, 2.0**52])
    def test_agrees_with_exact_decimal_rounding(self, scale):
        """A double has an exact decimal value, and half away from zero on that value is what round must return."""
        generator = np.random.default_rng(7)
        magnitudes = scale * generator.uniform(0.0, 4.0, 200)
        ties = np.floor(magnitudes) + 0.5
        below_ties = np.nextafter(ties, 0.0)
        values = np.concatenate([magnitudes, ties, below_ties, -magnitudes, -ties, -below_ties])
        for value in values:
            exact = Decimal(float(value)).to_integral_value(rounding=ROUND_HALF_UP)
            assert int2str(float(value)) == str(int(exact))
