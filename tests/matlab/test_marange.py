"""Parity tests for matlab/marange.py.

MATLAB's ``start:step:stop`` INCLUDES the endpoint and takes
``floor((stop-start)/step) + 1`` points, up to a tolerance of
``2*eps*max(|start|,|stop|)`` that a whole-number start with a step of exactly 1
does without; ``np.arange`` excludes it and takes ``ceil(...)``. Float error
aside, the two counts differ exactly when the interval is a whole number of
steps. Padding the stop by a full step (``np.arange(a, b + s, s)``) repairs that
case and adds a point in every other; padding by ``s/2`` adds one whenever the
fractional part of ``(stop-start)/step`` exceeds one half.

Ground truth is MATLAB R2026a's builtin colon, measured. Every finite colon below
is one MATLAB evaluated: in a probe of 200 colons, in probes of 4440 random and
501 edge colons (read back from the ``.mat`` MATLAB saved), or in eleven more.

Coverage: SCOPE31-PARTIAL — pins the colon convention, the count at the edge of
the tolerance, the empty result for a stop just before the start, the values
bit for bit (the snapped last point and the midpoint rule), the
integer-start-and-step branches, the negative-step directions and the grumble.
It does not pin the sign of a zero first element, and the grumble's refusals
are where MATLAB returns a value.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import marange


class TestEndpointConvention:
    """MATLAB includes the endpoint when the step lands on it."""

    def test_endpoint_is_included(self):
        # 0:0.5:1 is three points in MATLAB; np.arange(0,1,0.5) is two
        assert np.allclose(marange(0.0, 0.5, 1.0), [0.0, 0.5, 1.0])

    def test_numpy_would_have_dropped_it(self):
        assert len(marange(0.0, 0.5, 1.0)) == len(np.arange(0.0, 1.0, 0.5)) + 1

    def test_integer_range(self):
        assert np.array_equal(marange(1, 1, 5), [1, 2, 3, 4, 5])

    def test_single_point_when_start_equals_stop(self):
        assert np.array_equal(marange(0.0, 1.0, 0.0), [0.0])


class TestTolerance:
    """Float error in the division must not drop the final point."""

    def test_tenths_reach_one(self):
        # 1/0.1 rounds to exactly 10.0, so a bare floor also gives 11 points here
        assert len(marange(0.0, 0.1, 1.0)) == 11

    def test_tenths_reach_three_tenths(self):
        # 0.3/0.1 is 2.9999999999999996: a bare floor gives 3 points, MATLAB 4
        assert len(marange(0.0, 0.1, 0.3)) == 4

    def test_last_point_is_the_endpoint(self):
        assert marange(0.0, 0.1, 1.0)[-1] == pytest.approx(1.0)

    def test_tolerance_scales_with_magnitude(self):
        # An absolute epsilon would be meaningless at NMR frequencies
        assert len(marange(-1e6, 1e6 / 10, 1e6)) == 21


class TestNegativeStep:
    """A descending colon counts down; a step pointing away yields nothing."""

    def test_descending(self):
        assert np.array_equal(marange(5, -1, 0), [5, 4, 3, 2, 1, 0])

    def test_step_pointing_away_is_empty(self):
        assert marange(0, -1, 5).size == 0

    def test_ascending_step_past_stop_is_empty(self):
        assert marange(5, 1, 0).size == 0


class TestStopJustBeforeStart:
    """A stop a few ulp BEFORE the start is empty: no tolerance on the direction.

    Each row is ``(start, step, stop)`` with the stop 1 to 4 ulp before the start,
    against the step, and MATLAB R2026a returned an empty row for every one: taken
    from the 55 such colons in the probes.
    """

    # fmt: off
    CASES = [
        (1.0,           0.1,   0.9999999999999999),
        (0.1,           0.1,   0.09999999999999996),
        (-2.25,        -0.3,  -2.2499999999999996),
        (25.0,         -2.5,   25.000000000000004),
        (28.0,          1.0,   27.999999999999996),
        (28.0,          2.0,   27.999999999999986),
        (5.0,          -1.0,   5.000000000000001),
        (-358849200.0, -12.5, -358849199.9999999),
        (0.0,           1.0,  -5e-324),
    ]
    # fmt: on

    @pytest.mark.parametrize('start, step, stop', CASES)
    def test_is_empty_as_in_matlab(self, start, step, stop):
        assert marange(start, step, stop).size == 0


class TestPlotUfRegression:
    """The two ``plot_uf`` axes, as cases of the colon convention.

    Neither is a ``marange`` call: upstream builds ``axis_f1`` as one tick per
    data row and ``axis_f2`` as the closed-form fftshift axis. The cases below
    pin the colon convention itself.
    """

    def test_conventional_axis_matches_matlab(self):
        # (stop-start)/step == 49.928 -> MATLAB 50, padded np.arange 51
        axis = marange(-347.2222222222222, 13.888888888888889, 346.2222222222222)
        assert len(axis) == 50

    def test_padded_arange_is_the_wrong_answer(self):
        start, step, stop = -347.2222222222222, 13.888888888888889, 346.2222222222222
        assert len(np.arange(start, stop + step / 2, step)) == 51
        assert len(marange(start, step, stop)) == 50

    def test_historical_uf_colon_gives_121_points(self):
        # 2000/16.666666666666668 is 119.99999999999999: a bare floor would give 119 steps and 120 points, and
        # MATLAB's rounded count of 120 steps overshoots the stop by 2.3e-13, inside its tolerance, so it stands
        assert len(marange(-1000.0, 16.666666666666668, 1000.0)) == 121


class TestMatlabCountsNearAStepMultiple:
    """A stop a few ulp BELOW a step multiple must not gain that point.

    Each row is ``(start, step, stop, MATLAB count, MATLAB last element)``, the
    eleven colons of the 200-colon probe on which a tolerance of
    ``4*eps*max(|a|,|b|)/|step|`` added before a floor keeps one point too many
    and so returns a last element beyond ``stop``.
    """

    # fmt: off
    CASES = [
        (9.0,    0.25,  21.49999999999999,   50, 21.25),
        (9.2,   -0.3,   -8.19999999999999,   58, -7.899999999999999),
        (9.94,   0.2,   17.13999999999999,   36, 16.939999999999998),
        (-5.439, 0.7,    0.8609999999999943,  9, 0.1609999999999996),
        (-6.374, -0.1, -12.073999999999993,  57, -11.974),
        (-7.72,  0.1,   -2.7200000000000073, 50, -2.8199999999999994),
        (2.65,  -0.1,   -3.149999999999998,  58, -3.0500000000000003),
        (-5.363, 0.7,   -1.8630000000000058,  5, -2.5630000000000006),
        (-7.9,   0.2,    2.8999999999999924, 54, 2.700000000000001),
        (9.0,    0.2,   18.59999999999999,   48, 18.4),
        (9.4,    0.1,   12.099999999999993,  27, 12.0),
    ]
    # fmt: on

    @pytest.mark.parametrize('start, step, stop, count, last', CASES)
    def test_count_matches_matlab(self, start, step, stop, count, last):
        assert marange(start, step, stop).size == count

    @pytest.mark.parametrize('start, step, stop, count, last', CASES)
    def test_last_element_matches_matlab(self, start, step, stop, count, last):
        assert marange(start, step, stop)[-1] == last


class TestMatlabValues:
    """Values bit for bit: MATLAB fills from both ends and snaps the last point.

    Every vector below is MATLAB R2026a's output, compared with ``==``.
    """

    def test_last_point_is_snapped_to_stop(self):
        # 3*0.1 is 0.30000000000000004; MATLAB ends on the stop it was given
        assert np.array_equal(marange(0.0, 0.1, 0.3), [0.0, 0.1, 0.19999999999999998, 0.3])

    def test_upper_half_is_built_down_from_the_stop(self):
        # start + k*step would give 0.49999999999999994 -> 0.5 at k = 4
        expected = [0.1, 0.2, 0.30000000000000004, 0.4, 0.49999999999999994, 0.6, 0.7]
        assert np.array_equal(marange(0.1, 0.1, 0.7), expected)

    def test_midpoint_of_same_sign_ends_is_start_plus_half_the_span(self):
        # (start+last)/2 is 1.4000000000000001; MATLAB gives start+(last-start)/2
        expected = [-0.6, -0.8, -1.0, -1.2000000000000002, -1.4, -1.6, -1.8000000000000003, -2.0, -2.2]
        assert np.array_equal(marange(-0.6, -0.2, -2.2), expected)

    def test_midpoint_of_opposite_sign_ends_is_the_plain_average(self):
        # start+(last-start)/2 is 28.08000000000001; MATLAB gives (start+last)/2
        # fmt: off
        expected = [-1.12, 6.18, 13.48, 20.779999999999998, 28.080000000000013,
                    35.380000000000024, 42.68000000000002, 49.980000000000025, 57.28000000000002]
        # fmt: on
        assert np.array_equal(marange(-1.12, 7.3, 57.28000000000002), expected)

    def test_midpoint_of_opposite_sign_ends_on_a_descending_range(self):
        # fmt: off
        expected = [0.46, 0.36, 0.26, 0.15999999999999998, 0.06, -0.04000000000000001,
                    -0.14, -0.24, -0.34, -0.44000000000000006, -0.54]
        # fmt: on
        assert np.array_equal(marange(0.46, -0.1, -0.540000000001), expected)

    @pytest.mark.parametrize(
        'start, step, stop, value',
        [
            (1.0, 0.1, 1.0000000000000004, 1.0000000000000002),
            (-2.25, -0.3, -2.250000000000001, -2.2500000000000004),
            (1000000.5, 0.1, 1000000.5000000002, 1000000.5000000001),
            (-7.3274, 0.3, -7.327399999999998, -7.327399999999999),
        ],
    )
    def test_lone_point_is_halfway_to_a_stop_within_tolerance(self, start, step, stop, value):
        # The last point is snapped onto the stop, then the midpoint rule sets the one element
        assert np.array_equal(marange(start, step, stop), [value])

    @pytest.mark.parametrize(
        'start, step, stop, index, value',
        [
            (-5.0, 0.2, 4.600000000005001, 30, 1.0000000000000013),
            (-6.498, -0.3, -16.398000000000007, 31, -15.798000000000007),
            (-7.287, 0.3333333333333333, 1.379666666659379, 21, -0.28700000000000103),
        ],
    )
    def test_elements_the_old_accumulation_missed_by_five_ulp(self, start, step, stop, index, value):
        assert marange(start, step, stop)[index] == value

    def test_returns_doubles_for_integer_arguments(self):
        # MATLAB's 1:1:5 is class double
        assert marange(1, 1, 5).dtype == np.float64


class TestIntegerStartAndStep:
    """Integer start and step: every point is ``start + k*step``, never snapped.

    MATLAB's builtin departs from Moler's published ``colonop`` here, measured
    on the 4440-colon probe: a unit step counts ``floor(stop) - start`` with no
    tolerance, any other integer step counts with the tolerance, and neither
    moves the last point onto ``stop``.
    """

    def test_unit_step_counts_without_tolerance(self):
        # 40 lies 1.4e-14 beyond the stop, inside the tolerance, and is still dropped
        y = marange(-37.0, 1.0, 39.999999999999986)
        assert y.size == 77
        assert y[-1] == 39.0

    def test_unit_step_last_point_is_not_snapped(self):
        # colonop would end on the stop, 144.00000000000003
        assert np.array_equal(marange(41.0, 1.0, 144.00000000000003), np.arange(41.0, 145.0))

    def test_integer_step_counts_with_tolerance(self):
        # 248 lies 5.7e-14 beyond the stop, inside the tolerance, and is kept
        y = marange(18.0, 2.0, 247.99999999999994)
        assert np.array_equal(y, 18.0 + 2.0 * np.arange(116))

    def test_negative_unit_step_counts_with_tolerance(self):
        y = marange(10.0, -1.0, -65.99999999999999)
        assert y.size == 77
        assert y[-1] == -66.0

    def test_negative_integer_step_counts_with_tolerance(self):
        y = marange(-48.0, -3.0, -209.99999999999994)
        assert y.size == 55
        assert y[-1] == -210.0

    def test_one_to_ten(self):
        assert np.array_equal(marange(1, 1, 10), np.arange(1.0, 11.0))

    def test_half_integer_start_is_the_general_branch(self):
        assert np.array_equal(marange(-7.5, 1, 7.5), np.arange(-7.5, 8.0))


class TestGrumble:
    """Errors must never pass silently."""

    def test_zero_step_rejected(self):
        with pytest.raises(ValueError, match='non-zero'):
            marange(0.0, 0.0, 1.0)

    def test_non_finite_rejected(self):
        with pytest.raises(ValueError, match='finite'):
            marange(0.0, 1.0, np.inf)

    def test_non_scalar_start_rejected(self):
        with pytest.raises(ValueError, match='start'):
            marange(np.array([0.0, 1.0]), 1.0, 5.0)
