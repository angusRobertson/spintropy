"""Tests for src/spintropy/matlab/num2str.py.

Every expectation below marked "MATLAB R2025b" was MEASURED, not derived from
reading num2str.m. The values are repeated here because a
test that cites a measurement it does not carry is a test that silently
stops being about the measurement.

There is no num2str.m in Spinach -- it is a MATLAB builtin -- so this file has
no upstream oracle to mirror and the MATLAB interpreter itself is the oracle.

Coverage: FULL for the branches this module implements. The two
remaining refused branches (2-D, format-string) are pinned as refusals. The
complex branch is implemented and measured; see TestComplex.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import int2str, num2str


class TestScalarNoPrecision:
    """num2str(x) on a real scalar."""

    @pytest.mark.parametrize(
        ('value', 'expected'),
        [
            (0, '0'),
            (7, '7'),
            (-7, '-7'),
            (2.0, '2'),
            (1e6, '1000000'),
            (2.5, '2.5'),
            (np.pi, '3.1416'),
            (1 / 3, '0.33333'),
            (1e-15, '1e-15'),
            (100.0, '100'),
        ],
    )
    def test_matches_matlab(self, value, expected):
        assert num2str(value) == expected

    def test_negative_zero_is_cleared(self):
        """A negative zero prints as '0'."""
        assert num2str(-0.0) == '0'

    @pytest.mark.parametrize(
        ('value', 'expected'),
        [(np.nan, 'NaN'), (np.inf, 'Inf'), (-np.inf, '-Inf')],
    )
    def test_non_finite_takes_matlabs_spelling(self, value, expected):
        """MATLAB R2025b measured: 'NaN', 'Inf', '-Inf', never Python's lower case."""
        assert num2str(value) == expected

    def test_numpy_scalars_are_accepted(self):
        """MATLAB isscalar is numel(x)==1, so a size-one array is a scalar there."""
        assert num2str(np.int64(42)) == '42'
        assert num2str(np.float64(2.5)) == '2.5'
        assert num2str(np.array([7])) == '7'


class TestScalarWithPrecision:
    """num2str(x, precision), which routes through the recycled %g format."""

    @pytest.mark.parametrize(
        ('value', 'precision', 'expected'),
        [
            (np.pi, 4, '3.142'),
            (np.pi, 8, '3.1415927'),
            (1 / 3, 2, '0.33'),
            (1e6, 3, '1e+06'),
        ],
    )
    def test_matches_the_helper_it_replaces(self, value, precision, expected):
        assert num2str(value, precision) == expected

    @pytest.mark.parametrize(
        ('value', 'expected'),
        [(np.nan, 'NaN'), (np.inf, 'Inf'), (-np.inf, '-Inf')],
    )
    def test_non_finite_keeps_matlabs_spelling_here_too(self, value, expected):
        """A non-finite value with a precision keeps MATLAB's spelling.

        MATLAB R2025b measured num2str(NaN,4) as 'NaN' and num2str(-Inf,16) as
        '-Inf', in every precision tried, where '{:.{}g}'.format gives
        'nan'/'inf'/'-inf'.
        """
        assert num2str(value, 4) == expected
        assert num2str(value, 16) == expected

    def test_precision_is_rounded_as_matlab_rounds_it(self):
        """A non-integer precision is rounded to an integer before it is used."""
        assert num2str(np.pi, 4.4) == num2str(np.pi, 4)


class TestIntegerVector:
    """A whole-numbered array routes through int2str, which sizes one field for all."""

    @pytest.mark.parametrize(
        ('values', 'expected'),
        [
            ([1, -2, 3], '1 -2  3'),
            ([10, 200, 3000], '10   200  3000'),
            ([1, np.nan, 3], '1  NaN    3'),
            ([0, 0, 0], '0  0  0'),
            ([7], '7'),
        ],
    )
    def test_matches_matlab(self, values, expected):
        """MATLAB R2025b measured, character for character including the padding."""
        assert num2str(values) == expected

    def test_non_finite_sizes_the_field_as_a_three_digit_number(self):
        """A non-finite element widens every field, the finite ones included.

        MATLAB R2025b prints num2str([1 NaN 3]) as '1  NaN    3', with four
        spaces before the 3, where [1 3] gives '1  3'.
        """
        assert num2str([1, np.nan, 3]) == '1  NaN    3'
        assert num2str([1, 3]) == '1  3'

    def test_empty_is_an_empty_string(self):
        assert num2str([]) == ''
        assert num2str(np.array([])) == ''


class TestFloatVector:
    """A non-whole array takes the recycled %g branch with the sign padding."""

    @pytest.mark.parametrize(
        ('values', 'expected'),
        [
            ([1.5, -2.5], '1.5        -2.5'),
            ([1e-5, 2e6], '1e-05           2000000'),
        ],
    )
    def test_matches_matlab(self, values, expected):
        """MATLAB R2025b measured."""
        assert num2str(values) == expected

    def test_an_exponent_minus_is_not_treated_as_an_element_boundary(self):
        """The minus of an exponent is not an element boundary.

        Read as the start of a negative element, the minus inside '1e-05' would
        get a space inserted into the middle of the number.
        """
        assert '1e-05' in num2str([1e-5, 2e6])
        assert '1e -05' not in num2str([1e-5, 2e6])


class TestComplex:
    """num2str on complex input.

    Every expectation was MEASURED against MATLAB R2025b, 46 cases of which
    these are the ones that pin a branch. The comparison
    agreed 46/46.
    """

    @pytest.mark.parametrize(
        ('value', 'expected'),
        [
            (complex(1.5, 2.5), '1.5+2.5i'),
            (complex(-1.5, -2.5), '-1.5-2.5i'),
            (complex(0, 1), '0+1i'),
            (complex(0, -1), '0-1i'),
            (complex(3.14159265, 2.71828183), '3.1416+2.7183i'),
            (complex(100, 0.5), '100+0.5i'),
            (complex(1e-9, 2e-9), '1e-09+2e-09i'),
            # A non-finite part stands in as a three-digit number for the width only
            (complex(float('nan'), 1), 'NaN+1i'),
            (complex(1, float('inf')), '1+Infi'),
            (complex(1, float('-inf')), '1-Infi'),
        ],
    )
    def test_scalar(self, value, expected):
        assert num2str(value) == expected

    def test_a_zero_imaginary_part_narrows_to_real(self):
        """A zero imaginary part prints as a real value; numpy keeps such a value complex, so `num2str` narrows it."""

        assert num2str(complex(3, 0)) == '3'
        assert num2str(np.array([1 + 0j, 2 + 0j])) == '1  2'

    def test_precision_reaches_both_parts(self):
        assert num2str(complex(3.14159265, 2.71828183), 8) == '3.1415927+2.7182818i'
        assert num2str(complex(3.14159265, 2.71828183), 2) == '3.1+2.7i'

    def test_a_vector_is_padded_to_a_doubled_forced_width(self):
        """The complex branch sets force_width = 2*force_width + 2, which dominates."""

        assert num2str(np.array([1.5 + 2.5j, -3 + 4j])) == '1.5+2.5i                    -3+4i'
        assert num2str(np.array([1 + 1j, 2 + 2j, 3 + 3j])) == '1+1i   2+2i   3+3i'

    def test_a_negative_zero_imaginary_part_follows_the_FORMAT(self):
        """'%g' keeps the sign of a negative zero and '%d' loses it, and MATLAB shows both."""

        values = np.array([complex(1, -0.0), complex(2, 1)])

        # whole numbers take the '%d' arm, where the negative zero does not survive
        assert num2str(values) == '1+0i   2+1i'

        # an explicit precision takes the '%g' arm, where it does
        assert num2str(values, 3) == '1-0i                 2+1i'


class TestRefusals:
    """The two branches this module does not implement must fail loudly."""

    def test_two_dimensional_is_refused(self):
        with pytest.raises(ValueError, match='one-dimensional'):
            num2str([[1, 2], [3, 4]])

    def test_a_format_string_is_refused(self):
        """MATLAB accepts num2str(x,'%5.2f'); no call site in this tree does."""
        with pytest.raises(ValueError, match='format string'):
            num2str(np.pi, '%5.2f')

    def test_non_numeric_is_refused(self):
        with pytest.raises(ValueError, match='numeric'):
            num2str({'not': 'a number'})

    def test_a_string_passes_through_unchanged(self):
        """A string is returned unchanged."""
        assert num2str('already text') == 'already text'


class TestNegativeZeroOfAComplexValue:
    """Adding zero to the real part clears a negative zero there and leaves the imaginary part."""

    @pytest.mark.parametrize(
        ('value', 'precision', 'expected'),
        [
            (complex(-0.0, -2.5), None, '0-2.5i'),
            (complex(-0.0, 1.5), None, '0+1.5i'),
            (complex(-0.0, 1.0), 3, '0+1i'),
        ],
    )
    def test_the_real_part_is_cleared(self, value, precision, expected):
        assert num2str(value, precision) == expected

    def test_a_product_that_leaves_a_negative_zero_prints_without_it(self):
        assert num2str(-1j * 2.5) == '0-2.5i'

    def test_a_positive_real_part_is_unchanged(self):
        assert num2str(complex(1.5, -2.5)) == '1.5-2.5i'


class TestAWholeArrayHoldingInfinity:
    """Inf passes the whole-number test, so the array goes through int2str and its integer field width."""

    @pytest.mark.parametrize(
        'values',
        [[1.0, np.inf, 3.0], [-np.inf, 2.0], [np.inf, -np.inf], [1.0, np.nan, np.inf]],
    )
    def test_the_text_is_int2strs(self, values):
        assert num2str(np.array(values)) == int2str(np.array(values))

    def test_the_width_is_the_three_digit_stand_in_width(self):
        assert num2str(np.array([1.0, np.inf, 3.0])) == '1  Inf    3'

    def test_a_non_whole_finite_beside_infinity_keeps_the_g_format(self):
        assert num2str(np.array([1.5, np.inf])) != int2str(np.array([1.5, np.inf]))


class TestWhatMatlabPrintedForTheseEdges:
    """MATLAB R2025b printed each of these strings."""

    @pytest.mark.parametrize(
        ('values', 'expected'),
        [
            ([1.0, np.inf, 3.0], '1  Inf    3'),
            ([-np.inf, 2.0], '-Inf    2'),
            ([np.nan, np.inf], 'NaN  Inf'),
            ([np.inf, 1.5], 'Inf           1.5'),
            ([1.0, np.nan, 3.0], '1  NaN    3'),
            ([np.inf, -np.inf], 'Inf -Inf'),
            ([np.inf], 'Inf'),
            ([-np.inf], '-Inf'),
        ],
    )
    def test_arrays_holding_a_non_finite_value(self, values, expected):
        assert num2str(np.array(values)) == expected

    @pytest.mark.parametrize(
        ('value', 'precision', 'expected'),
        [
            (complex(-0.0, -2.5), None, '0-2.5i'),
            (complex(-0.0, 1.5), None, '0+1.5i'),
            (complex(-0.0, 1.0), 3, '0+1i'),
            (complex(-0.0, 1.0), None, '0+1i'),
            (complex(1.5, 2.5), None, '1.5+2.5i'),
            (complex(1.5, -2.0), None, '1.5-2i'),
        ],
    )
    def test_complex_scalars(self, value, precision, expected):
        assert num2str(value, precision) == expected

    def test_a_complex_vector_clears_each_negative_zero_real_part(self):
        assert num2str(np.array([complex(-0.0, 1.5), 2 + 1j])) == '0+1.5i                     2+1i'

    def test_an_odd_integer_beyond_two_to_the_52_prints_itself(self):
        assert num2str(4503599627370497.0) == '4503599627370497'
