"""Tests for src/spintropy/matlab/histcounts.py, against MATLAB R2025b.

The expected edges and counts below are what MATLAB R2025b's histogram() returned when it was given the same data
alone, measured on 2026-11-16, with two exceptions. test_nan_do_not_count_in_n adds 35000 NaN to values that MATLAB
binned with 100 NaN and two infinities, a set MATLAB never binned, and expects the edges MATLAB gave those; that n
leaves NaN out was measured on a thousand other values with 7000 NaN or Inf. The refusals, and the test that bins one
set in two shapes, compare with no MATLAB value. histcounts() chose the same edges as histogram() in every case
measured. The data are built here by formulas whose every step is one correctly rounded operation taken in MATLAB's
order, so they are the doubles MATLAB binned: fractional parts of k times a constant, a sum of twelve such sequences,
scalings of it, and constants.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.matlab.histcounts import histcounts

# The constant the fractional-part sequences step by
GOLDEN = 0.6180339887498949

# The twelve constants whose fractional-part sequences make the Irwin-Hall sum
# fmt: off
MULTIPLIERS = (0.4142135623730951, 0.7320508075688772, 0.2360679774997898, 0.6457513110645907,
               0.3166247903554, 0.6055512754639891, 0.1231056256176606, 0.3588989435406736,
               0.7958315233127191, 0.3851648071345037, 0.5677643628300219, 0.0827625302982193)
# fmt: on


def fractions(count):
    """Fractional parts of k*GOLDEN for k = 1 to count, as MATLAB's mod((1:count)'*golden, 1)."""
    return np.mod(np.arange(1, count + 1, dtype=float) * GOLDEN, 1.0)


def irwin_hall():
    """The twelve fractional-part sequences of 5000 terms, summed in order, less six."""
    k = np.arange(1, 5001, dtype=float)
    total = np.zeros(5000)
    for multiplier in MULTIPLIERS:
        total = total + np.mod(k * multiplier, 1.0)
    return total - 6.0


class TestScottsWidth:
    """Data with a spread: Scott's width, rounded to 1, 2, 3, 5 or 10 times its power of ten."""

    # Scott's mantissa of each scaling, between the nearest-value threshold and the geometric mean of its neighbours
    # fmt: off
    WINDOWS = [
        (7.1680999999999999, 46, -24.0, -23.0, 22.0),
        (12.176, 40, -42.0, -40.0, 38.0),
        (19.344100000000001, 42, -66.0, -63.0, 60.0),
        (35.840499999999999, 46, -120.0, -115.0, 110.0),
        (41.732100000000003, 27, -140.0, -130.0, 130.0),
    ]
    # fmt: on

    @pytest.mark.parametrize(('scale', 'bins', 'first', 'second', 'last'), WINDOWS)
    def test_the_width_is_the_nearest_nice_value(self, scale, bins, first, second, last):
        """Mantissas 1.46, 2.48, 3.94, 7.3 and 8.5 take 1, 2, 3, 5 and 10, where geometric means would take the next."""
        _, edges = histcounts(scale * irwin_hall())
        assert edges.size - 1 == bins
        assert (edges[0], edges[1], edges[-1]) == (first, second, last)

    def test_the_edges_are_the_first_edge_plus_whole_widths(self):
        """A width of 3 times 0.1, from below zero: each edge is the first plus k widths, not k times the width."""
        # fmt: off
        expected = [-5.4, -5.1000000000000005, -4.800000000000001, -4.5, -4.2, -3.9000000000000004, -3.6, -3.3, -3.0,
                    -2.7, -2.4, -2.0999999999999996, -1.7999999999999998, -1.5, -1.1999999999999993,
                    -0.8999999999999995, -0.5999999999999996, -0.2999999999999998, 0.0, 0.3000000000000007,
                    0.6000000000000005, 0.9000000000000004, 1.200000000000001, 1.5000000000000009, 1.8000000000000007,
                    2.1000000000000005, 2.4000000000000004, 2.700000000000001, 3.0000000000000018, 3.3000000000000007,
                    3.6000000000000014, 3.9000000000000004, 4.200000000000001, 4.500000000000002, 4.800000000000001]
        # fmt: on
        _, edges = histcounts(1.5710900000000001 * irwin_hall())
        np.testing.assert_array_equal(edges, expected)

    def test_the_sum_of_twelve_sequences_unscaled(self):
        """Width 2 times 0.1 over -3.4 to 3.2, every edge as MATLAB returned it."""
        # fmt: off
        expected = [-3.4000000000000004, -3.2, -3.0000000000000004, -2.8000000000000003, -2.6000000000000005,
                    -2.4000000000000004, -2.2, -2.0, -1.8000000000000003, -1.6000000000000003, -1.4000000000000004,
                    -1.2000000000000002, -1.0, -0.8000000000000003, -0.6000000000000001, -0.40000000000000036,
                    -0.20000000000000018, 0.0, 0.19999999999999973, 0.3999999999999999, 0.5999999999999996,
                    0.7999999999999998, 1.0, 1.2000000000000002, 1.4000000000000004, 1.5999999999999996,
                    1.7999999999999998, 2.0, 2.2, 2.4000000000000004, 2.5999999999999996, 2.8, 3.0, 3.2]
        # fmt: on
        counts, edges = histcounts(irwin_hall())
        np.testing.assert_array_equal(edges, expected)
        assert (counts.sum(), counts.max()) == (5000, 425)

    def test_a_core_with_far_tails_takes_its_width_from_the_whole_spread(self):
        """A spread of 70 with tails out to 1e5, as the deviation data of a fitted spectrum have: width 300."""
        tails = 10.0 * (1.0 / (fractions(2000) - 0.5))
        counts, edges = histcounts(np.concatenate([70.0 * irwin_hall(), tails]))
        assert (edges.size - 1, edges[0], edges[1], edges[-1]) == (477, -115800.0, -115500.0, 27300.0)
        assert (counts.sum(), counts.max()) == (7000, 3463)

    # Two values 0 and d: one bin from 0 to the width, which is the nice value times MATLAB's 10^e
    # fmt: off
    POWERS = [
        (6.1090197815337544e-06, 9.9999999999999991e-06),
        (1.1199869599478551e+23, 1.9999999999999998e+23),
        (6.1090197815337549e+28, 1.0000000000000001e+29),
        (4.3272223452530759e+42, 9.9999999999999989e+42),
    ]
    # fmt: on

    @pytest.mark.parametrize(('value', 'width'), POWERS)
    def test_the_power_of_ten_is_matlabs(self, value, width):
        """At 1e-5, 1e23, 1e29 and 1e42 MATLAB's 10^e is a unit in the last place off the nearest double."""
        _, edges = histcounts(np.array([0.0, value]))
        np.testing.assert_array_equal(edges, [0.0, width])

    def test_the_power_of_ten_reaches_the_edges(self):
        """Width 2 times MATLAB's 10^-5, a unit in the last place under 2e-05, carried into every edge."""
        _, edges = histcounts(0.000108012 * irwin_hall())
        assert edges.size - 1 == 35
        assert (edges[0], edges[1], edges[23], edges[-1]) == (
            -0.00035999999999999997,
            -0.00033999999999999997,
            9.999999999999999e-05,
            0.0003399999999999999,
        )


class TestOuterEdges:
    """The first edge is never above the smallest value, and the last never below the largest."""

    def test_a_first_multiple_above_the_smallest_value_gives_way_to_it(self):
        """-1000 on a multiple of a width a unit in the last place under 5e-05: the first edge is -1000 itself."""
        counts, edges = histcounts(np.array([-1000.0, -999.9999683772234]))
        np.testing.assert_array_equal(edges, [-1000.0, -999.99995])
        np.testing.assert_array_equal(counts, [2])

    def test_a_decimal_smallest_value_on_a_tenth(self):
        """483220.8 on a multiple of 0.1 that rounds above it."""
        _, edges = histcounts(np.array([483220.8, 483220.8610901978]))
        np.testing.assert_array_equal(edges, [483220.8, 483220.89999999997])

    def test_a_last_edge_below_the_largest_value_takes_one_more_bin(self):
        """-1.0 on a multiple of 0.2 that the edges built from the first one miss: a second bin."""
        counts, edges = histcounts(np.array([-1.1119986959947856, -1.0]))
        np.testing.assert_array_equal(edges, [-1.2000000000000002, -1.0000000000000002, -0.8000000000000002])
        np.testing.assert_array_equal(counts, [1, 1])


class TestIntegers:
    """Integers of magnitude up to 2^52 over a range of at most 50: one bin per integer."""

    def test_a_range_of_50_takes_one_bin_per_integer(self):
        counts, edges = histcounts(np.floor(51.0 * fractions(500)))
        np.testing.assert_array_equal(edges, np.arange(-0.5, 51.0))
        assert counts.sum() == 500

    def test_a_range_of_51_takes_scotts_width(self):
        """Counts pinned too: each bin holds its left edge, the last bin both."""
        counts, edges = histcounts(np.floor(52.0 * fractions(500)))
        np.testing.assert_array_equal(edges, np.arange(0.0, 56.0, 5.0))
        np.testing.assert_array_equal(counts, [49, 47, 48, 48, 49, 48, 48, 48, 48, 48, 19])

    def test_twenty_integers(self):
        _, edges = histcounts(np.floor(20.0 * fractions(500)))
        np.testing.assert_array_equal(edges, np.arange(-0.5, 20.0))

    def test_far_from_zero(self):
        """1e9 to 1e9+10: eleven bins, though the range is under sqrt(eps) of the magnitude."""
        counts, edges = histcounts(np.array([1e9, 1e9 + 10.0]))
        np.testing.assert_array_equal(edges, 1e9 - 0.5 + np.arange(12.0))
        np.testing.assert_array_equal(counts, [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1])

    def test_at_two_to_the_52_the_edges_are_matlabs_colon(self):
        """2^52+1/2 rounds to 2^52, and the colon builds its second half from that end."""
        counts, edges = histcounts(np.array([2.0**52 - 2.0, 2.0**52]))
        np.testing.assert_array_equal(edges, [4503599627370493.5, 4503599627370494.5, 4503599627370495.0, 2.0**52])
        np.testing.assert_array_equal(counts, [1, 0, 1])
        counts, edges = histcounts(np.array([-(2.0**52), -(2.0**52) + 2.0]))
        np.testing.assert_array_equal(edges, [-(2.0**52), -(2.0**52) + 1.0, -(2.0**52) + 2.0])
        np.testing.assert_array_equal(counts, [1, 1])

    def test_above_two_to_the_52_one_bin_holds_them(self):
        """Past 2^52 every double is an integer, and the integer rule stops."""
        _, edges = histcounts(np.array([2.0**52, 2.0**52 + 2.0]))
        np.testing.assert_array_equal(edges, [2.0**52, 2.0**52 + 2.0])
        _, edges = histcounts(np.array([5e15, 5e15 + 50.0]))
        np.testing.assert_array_equal(edges, [5e15, 5e15 + 50.0])


class TestOneBin:
    """A range of at most sqrt(eps) of the largest magnitude: one bin on the half-integers around the values."""

    @pytest.mark.parametrize(
        ('value', 'expected'),
        [(0.2, [-0.5, 0.5]), (0.25, [0.0, 0.5]), (-0.26, [-1.0, -0.0]), (1000000.2, [999999.5, 1000000.5])],
    )
    def test_one_value(self, value, expected):
        """From floor(2*min-1/2)/2 to ceil(2*max+1/2)/2, the sign of a zero edge included."""
        counts, edges = histcounts(np.full(3, value))
        np.testing.assert_array_equal(edges, expected)
        np.testing.assert_array_equal(np.signbit(edges), np.signbit(expected))
        np.testing.assert_array_equal(counts, [3])

    def test_a_range_of_exactly_sqrt_eps_of_the_magnitude_is_one_bin(self):
        _, edges = histcounts(np.array([-1000.0, -1000.0 + 1000.0 * 2.0**-26]))
        np.testing.assert_array_equal(edges, [-1000.5, -999.5])

    def test_a_wide_spread_far_from_zero(self):
        _, edges = histcounts(np.array([1000000000.3, 1000000005.7]))
        np.testing.assert_array_equal(edges, [1000000000.0, 1000000006.0])

    def test_integers_over_more_than_50_far_from_zero(self):
        _, edges = histcounts(np.array([1e10, 1e10 + 100.0]))
        np.testing.assert_array_equal(edges, [9999999999.5, 10000000100.5])


class TestValuesLeftOut:
    """NaN and Inf values are dropped before anything is counted, n included."""

    def test_nan_and_inf_change_nothing(self):
        values = np.concatenate([70.0 * irwin_hall(), np.full(100, np.nan), [np.inf, -np.inf]])
        counts, edges = histcounts(values)
        assert (edges.size - 1, edges[0], edges[1], edges[-1]) == (46, -240.0, -230.0, 220.0)
        assert counts.sum() == 5000

    def test_nan_do_not_count_in_n(self):
        """Seven times as many NaN would halve Scott's width if n counted them; MATLAB's edges for a thousand values
        stayed the same with 7000 NaN or Inf added."""
        values = np.concatenate([70.0 * irwin_hall(), np.full(35000, np.nan)])
        _, edges = histcounts(values)
        assert (edges.size - 1, edges[0], edges[1], edges[-1]) == (46, -240.0, -230.0, 220.0)

    @pytest.mark.parametrize('values', [np.zeros(0), np.array([np.nan, np.nan])])
    def test_no_values_take_one_bin_from_0_to_1(self, values):
        counts, edges = histcounts(values)
        np.testing.assert_array_equal(edges, [0.0, 1.0])
        np.testing.assert_array_equal(counts, [0])

    def test_any_shape_is_binned_as_its_values(self):
        _, flat = histcounts(irwin_hall())
        _, square = histcounts(irwin_hall().reshape(50, 100))
        np.testing.assert_array_equal(flat, square)


class TestRefusals:
    """What histcounts will not bin."""

    def test_complex_data(self):
        with pytest.raises(ValueError, match='x must be real'):
            histcounts(np.array([1.0 + 1.0j, 2.0]))

    def test_text(self):
        with pytest.raises(ValueError, match='x must be a numeric array'):
            histcounts(np.array(['a', 'b']))

    @pytest.mark.parametrize('value', [1e152, 1e-152])
    def test_a_width_beyond_the_measured_powers_of_ten(self, value):
        """Scott's width near 2e152 or 2e-152, past the exponents whose 10^e MATLAB was measured giving."""
        with pytest.raises(ValueError, match='outside 1e-150 to 1e151'):
            histcounts(np.array([0.0, value]))

    def test_a_range_whose_deviation_overflows(self):
        with pytest.raises(ValueError, match='too large or too small'):
            histcounts(np.array([0.0, 1e200]))
