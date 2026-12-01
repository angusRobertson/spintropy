"""Tests for kernel/plotting/sweep2ticks.py.

For one point MATLAB's linspace(-sweep/2, sweep/2, 1) returns +sweep/2, which the function negates, so the
single tick is at offs - sweep/2. np.linspace returns -sweep/2 there.

Coverage: SCOPE31-PARTIAL - this pins the one-point axis, a five-point axis, and the numeric scalars the .m accepts.
"""

from __future__ import annotations

import struct

import numpy as np
import pytest

from spintropy import sweep2ticks


class TestTickAxis:
    """The axis runs downwards from the high edge of the sweep."""

    def test_one_point_is_the_low_edge_of_the_sweep(self):
        np.testing.assert_array_equal(sweep2ticks(10.0, 8.0, 1), [6.0])

    def test_five_points_run_from_high_to_low(self):
        np.testing.assert_allclose(sweep2ticks(10.0, 8.0, 5), [14.0, 12.0, 10.0, 8.0, 6.0], rtol=1e-14)


class TestAgainstMatlabToTheBit:
    """sweep2ticks.m in R2025b, printed with %bx: the axis is MATLAB's linspace to the bit."""

    def test_seven_points(self):
        matlab_bits = [
            '402c000000000000',
            '4029555555555555',
            '4026aaaaaaaaaaab',
            '4024000000000000',
            '4021555555555555',
            '401d555555555556',
            '4018000000000000',
        ]
        expected = [struct.unpack('>d', bytes.fromhex(word))[0] for word in matlab_bits]
        np.testing.assert_array_equal(sweep2ticks(10, 8, 7), expected)


class TestTheArgumentsAreNumericScalarsOfAnyClass:
    """The .m accepts any numeric class for the offset and the sweep, and any whole numeric value as the count."""

    @pytest.mark.parametrize('wrap', [np.int64, np.float64, np.array, lambda value: np.array([value])])
    @pytest.mark.parametrize('name', ['offs', 'sweep'])
    def test_a_numpy_offset_or_sweep_gives_the_python_numbers_bytes(self, name, wrap):
        arguments = {'offs': 10, 'sweep': 8, 'npoints': 7}
        reference = sweep2ticks(**arguments)
        arguments[name] = wrap(arguments[name])
        assert sweep2ticks(**arguments).tobytes() == reference.tobytes()

    def test_a_single_precision_offset_and_sweep_are_accepted(self):
        axis = sweep2ticks(np.float32(10.0), np.float32(8.0), 7)
        assert axis.tobytes() == sweep2ticks(10.0, 8.0, 7).tobytes()

    @pytest.mark.parametrize(
        'wrap', [float, np.float64, np.int64, np.float32, np.array, lambda value: np.array([value])]
    )
    def test_a_whole_numeric_npoints_of_any_class_gives_the_python_integers_bytes(self, wrap):
        reference = sweep2ticks(0, 600, 4096)
        wrapped = sweep2ticks(0, 600, wrap(4096))
        assert wrapped.shape == (4096,)
        assert wrapped.tobytes() == reference.tobytes()

    def test_the_row_failing_calls_work(self):
        assert sweep2ticks(0, 600, 4096.0).shape == (4096,)
        assert sweep2ticks(np.int64(0), 600, 4096).shape == (4096,)

    @pytest.mark.parametrize('bad', [True, np.array([1.0, 2.0]), np.array([]), 1.0 + 0j, '1'])
    def test_an_offset_or_sweep_that_is_not_a_numeric_real_scalar_is_refused(self, bad):
        with pytest.raises(ValueError, match='^offset must be a real scalar[.]$'):
            sweep2ticks(bad, 8.0, 7)
        with pytest.raises(ValueError, match='^sweep must be a real scalar[.]$'):
            sweep2ticks(10.0, bad, 7)

    @pytest.mark.parametrize('bad', [True, 0, 0.5, 4.5, np.float64(4.5), np.array([4, 5]), 4 + 0j, '4', np.nan, np.inf])
    def test_an_npoints_that_is_not_a_positive_whole_numeric_scalar_is_refused(self, bad):
        with pytest.raises(ValueError, match='^npoints must be a positive integer[.]$'):
            sweep2ticks(10.0, 8.0, bad)


# Four ways to hold one MATLAB scalar, each a 1x1 array there
SCALAR_HOLDERS = {
    '0-d': np.array,
    '(1,)': lambda value: np.array([value]),
    '(1, 1)': lambda value: np.array([[value]]),
    '(1, 1, 1)': lambda value: np.full((1, 1, 1), value),
}


@pytest.mark.parametrize('holder', SCALAR_HOLDERS.values(), ids=SCALAR_HOLDERS.keys())
def test_the_axis_takes_its_hand_values_however_the_three_arguments_are_held(holder):
    """The .m's axis is -linspace(-300,300,3)'+100, which is 400, 100 and -200, from high to low."""

    axis = sweep2ticks(holder(100.0), holder(600.0), holder(3))
    assert axis.shape == (3,)
    assert axis.tolist() == [400.0, 100.0, -200.0]


def test_the_axis_takes_its_hand_values_from_small_integer_classes_and_a_whole_float_count():
    """int8 and int16 are numeric classes, and 3.0 is a whole number, so each clause of the .m accepts them."""

    axis = sweep2ticks(np.int8(100), np.int16(600), 3.0)
    assert axis.tolist() == [400.0, 100.0, -200.0]
