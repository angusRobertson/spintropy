"""Tests for kernel/pulses/sawtooth.py, against MATLAB R2026a.

`sawtooth.m` computes `waveform=amplitude*(2*frequency*mod(time_grid,1/frequency)-1)`.
MATLAB's `mod` compensates for round-off and `np.mod` does not: at samples on a
period boundary MATLAB returns the tooth bottom, `-amplitude`, as the MATLAB
values below show, and `np.mod` often returns the tooth top instead, a
`2*amplitude` error in single samples.

The compensation is judged in the precision MATLAB's builtin works in: double,
unless both operands are single. The result is single when either operand is.
A remainder taken in the wrong precision puts a single-precision grid on the
wrong tooth just as surely, so that has tests of its own.

Every grid whose output is compared with a MATLAB value is MATLAB's to the
bit. `linspace(0,1,1001)` is `(0:1000)/1000`, which `np.linspace` is not.

Every MATLAB value below was measured on R2026a with only MATLAB Spinach's
`kernel/pulses` added to the path, so that `sawtooth` is Spinach's file and not
the Signal Processing Toolbox function of the same name.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.kernel.pulses.sawtooth import sawtooth


# --------------------------------------------------------------------------
# MATLAB mod's round-off compensation
# --------------------------------------------------------------------------


def test_period_boundaries_are_the_tooth_bottom_as_in_matlab():
    """MATLAB: `sawtooth(1.0,10.0,[0.3 0.7 0.9])` returns `-1 -1 -1`.

    `0.3/0.1` is `2.9999999999999996` in IEEE double, and MATLAB's `mod`
    returns 0 there, so the waveform sits at the tooth bottom.
    """

    waveform = sawtooth(1.0, 10.0, np.array([0.3, 0.7, 0.9]))
    assert np.array_equal(waveform, np.array([-1.0, -1.0, -1.0]))


def test_numpy_mod_alone_would_put_those_samples_at_the_tooth_top():
    """Negative control: the uncompensated formula is what the test above rejects."""

    time_grid = np.array([0.3, 0.7, 0.9])
    uncompensated = 1.0 * (2 * 10.0 * np.mod(time_grid, 1 / 10.0) - 1)
    assert np.all(uncompensated > 0.99)


def _matlab_unit_grid():
    """MATLAB's `linspace(0,1,1001)`, bit for bit.

    MATLAB's grid here is `(0:1000)/1000`. NumPy's `linspace` computes
    `start + i*step` instead and differs from it at 144 of the 1001 points,
    including the boundary `t=0.7`.
    """

    return np.arange(1001) / 1000.0


def test_the_unit_grid_is_matlabs():
    """The grid the next two tests feed sawtooth is the one MATLAB was measured on."""

    grid = _matlab_unit_grid()
    assert grid[0] == 0.0 and grid[-1] == 1.0
    assert int(np.sum(grid != np.linspace(0.0, 1.0, 1001))) == 144


def test_every_boundary_of_a_uniform_grid_is_the_tooth_bottom():
    """MATLAB: on `linspace(0,1,1001)` with `frequency=10`, all 11 boundaries are `-1`.

    NumPy's remainder alone puts 6 of the 11 at the tooth top on this grid, so
    the tooth is not even consistent from one period to the next without the
    compensation.
    """

    time_grid = _matlab_unit_grid()
    waveform = sawtooth(1.0, 10.0, time_grid)
    assert np.array_equal(waveform[::100], np.full(11, -1.0))
    uncompensated = 2 * 10.0 * np.mod(time_grid[::100], 1 / 10.0) - 1
    assert int(np.sum(uncompensated > 0.99)) == 6


def test_interior_samples_match_matlab():
    """Away from a boundary the compensation never fires, and MATLAB's values are kept.

    MATLAB, `linspace(0,1,1001)` at indices 2, 38, 551 and 1000 (1-based),
    printed with `%.17g`.
    """

    waveform = sawtooth(1.0, 10.0, _matlab_unit_grid())
    # fmt: off
    matlab = np.array([-0.97999999999999998, -0.26000000000000001,
                       4.4408920985006262e-16, 0.97999999999999909])
    # fmt: on
    assert np.array_equal(waveform[[1, 37, 550, 999]], matlab)


def test_an_integer_divisor_is_not_compensated():
    """At `frequency=1`, an integer divisor, sawtooth gives MATLAB's values.

    These are the samples of upstream's own `test_pulses_waveform_suite.m`.
    MATLAB: `sawtooth(2,1,[0 0.25 0.5 0.75 1.0])` is `-2 -1 0 1 -2`.
    """

    waveform = sawtooth(2, 1, np.array([0, 0.25, 0.5, 0.75, 1.0]))
    assert np.array_equal(waveform, np.array([-2.0, -1.0, 0.0, 1.0, -2.0]))


def test_a_boundary_just_off_round_off_is_not_zeroed():
    """A sample `1e-12` past a boundary is not zeroed.

    `0.3 + 1e-12` is about 18000 ulps past the boundary, so `mod` returns
    about `1e-12` and the sample sits just above the tooth bottom. MATLAB:
    `sawtooth(1.0,10.0,0.3+1e-12)` is `-0.999999999980001`.
    """

    waveform = sawtooth(1.0, 10.0, np.array([0.3 + 1e-12]))
    assert waveform[0] == pytest.approx(-0.999999999980001, rel=1e-15, abs=0.0)


def test_negative_times_follow_the_same_rule():
    """`mod` is floored, so `-0.3` is also a boundary. MATLAB: `sawtooth(1.0,10.0,[-0.3 -0.7])` is `-1 -1`.

    NumPy's remainder alone gives `-0.9999999999999994` and `-0.9999999999999983`.
    """

    waveform = sawtooth(1.0, 10.0, np.array([-0.3, -0.7]))
    assert np.array_equal(waveform, np.array([-1.0, -1.0]))


# --------------------------------------------------------------------------
# Single precision -- MATLAB's mod works in double unless BOTH are single
# --------------------------------------------------------------------------

# `single([0.3 0.7 0.9 1.7 2.3])`. None of these is on a boundary in double:
# single(0.3) is 0.300000011920929, a hair past it, and single(0.7) is
# 0.699999988079071, a hair short of it.
SINGLE_FIVE = np.array([0.3, 0.7, 0.9, 1.7, 2.3], dtype=np.float32)


def _single(text):
    """MATLAB's `%.9g` printout of a single array, which round-trips every float32 exactly."""

    return np.array([np.float32(word) for word in text.split()], dtype=np.float32)


def _single_unit_grid():
    """MATLAB's `single((0:1000)/1000)`: the double grid, rounded to single."""

    return (np.arange(1001) / 1000.0).astype(np.float32)


@pytest.mark.parametrize('frequency', [10, 10.0])
def test_a_single_grid_with_a_double_frequency_matches_matlab(frequency):
    """MATLAB: `sawtooth(1.0,10.0,single([0.3 0.7 0.9 1.7 2.3]))` is class single,
    `-0.999999762 0.999999762 0.999999523 -0.999999046 0.999999046`.

    The builtin computes `mod(single,double)` in DOUBLE and returns single:
    it gave `1.19209291e-08 0.0999999866 0.0999999791 4.76837165e-08
    0.0999999493`. A Python `10` or `10.0` is a weak scalar to NumPy, so an
    `np.mod` on the float32 grid would work in single, where `x/y` lands on an
    integer and the compensation zeroes three samples that MATLAB puts at the
    tooth top.
    """

    waveform = sawtooth(1.0, frequency, SINGLE_FIVE)
    assert waveform.dtype == np.float32
    assert np.array_equal(waveform, _single('-0.999999762 0.999999762 0.999999523 -0.999999046 0.999999046'))


def test_a_single_uniform_grid_with_a_double_frequency_matches_matlab_at_its_boundaries():
    """MATLAB: `sawtooth(1.0,10,single((0:1000)/1000))` at 1-based 501, 701, 901, 1001.

    `single(0.5)` and `single(1)` are exact, so both are boundaries and MATLAB
    returns `-1`. `single(0.7)` and `single(0.9)` fall just short of theirs, so
    MATLAB returns the tooth top. A remainder taken in single precision gets
    the first pair wrong without compensation, and the second pair wrong with it.
    """

    waveform = sawtooth(1.0, 10.0, _single_unit_grid())
    assert waveform.dtype == np.float32
    assert np.array_equal(waveform[[500, 700, 900, 1000]], _single('-1 0.999999762 0.999999523 -1'))


def test_a_single_grid_with_a_single_frequency_works_in_single_as_in_matlab():
    """MATLAB: `sawtooth(1.0,single(10),single([0.3 0.7 0.9 1.7 2.3]))` is `-1 -1 -1 -1 -1`.

    With both operands single, MATLAB's `mod` returned zero at all five, where
    `x/y` computed in single rounds onto an integer. Taking the remainder in
    double instead puts `0.7` and `0.9` at the tooth top.
    """

    waveform = sawtooth(1.0, np.float32(10.0), SINGLE_FIVE)
    assert waveform.dtype == np.float32
    assert np.array_equal(waveform, np.full(5, -1.0, dtype=np.float32))


@pytest.mark.parametrize('frequency', [np.float32(10.0), np.float32(7.0)])
def test_a_single_uniform_grid_with_a_single_frequency_ends_on_the_tooth_bottom(frequency):
    """MATLAB: `sawtooth(1.0,single(f),single((0:1000)/1000))` is `-1` at `t=1`, for f = 10 and 7.

    At `f=7` the divisor is `1/single(7) = 0.142857149`. In single, `1/y` is
    6.99999952, 4.8e-7 from 7; in double the same quotient is
    6.9999996870756291. A remainder taken in double precision leaves `t=1` at
    the tooth top.
    """

    waveform = sawtooth(1.0, frequency, _single_unit_grid())
    assert waveform.dtype == np.float32
    assert waveform[1000] == np.float32(-1.0)


def test_a_double_grid_with_a_single_frequency_matches_matlab():
    """MATLAB: `sawtooth(1.0,single(10),[0.3 0.7 0.9 1.7 2.3])` is class single,
    `0.999999881 0.999999881 0.999999762 0.999999523 0.999999285`.

    One single operand is enough for MATLAB's `mod` to return single, and
    one double operand is enough for it to work in double: it gave
    `0.099999994 0.099999994 0.0999999866 0.0999999791 0.0999999642`.
    """

    waveform = sawtooth(1.0, np.float32(10.0), np.array([0.3, 0.7, 0.9, 1.7, 2.3]))
    assert waveform.dtype == np.float32
    assert np.array_equal(waveform, _single('0.999999881 0.999999881 0.999999762 0.999999523 0.999999285'))


def test_a_numpy_double_frequency_promotes_a_single_grid_to_double():
    """A remaining divergence, pinned so that it is seen if it moves.

    MATLAB has one double class, so `np.float64(10.0)` is the same input to it
    as `10.0` and the answer is class single. NumPy treats an `np.float64`
    scalar as strong, so `2*frequency*r` promotes the float32 remainder to
    float64. The remainder is MATLAB's; only the two operations after it are
    carried in double where MATLAB rounds each to single, so the samples sit
    within one float32 ulp of MATLAB's (`2**-24` near 1) and never on the other
    tooth.
    """

    waveform = sawtooth(1.0, np.float64(10.0), SINGLE_FIVE)
    matlab = _single('-0.999999762 0.999999762 0.999999523 -0.999999046 0.999999046')
    assert waveform.dtype == np.float64
    assert np.all(np.abs(waveform - matlab.astype(np.float64)) <= 2.0**-24)


# --------------------------------------------------------------------------
# the rest of the contract
# --------------------------------------------------------------------------


def test_the_output_has_the_shape_of_the_time_grid():
    """`sawtooth.m` header: waveform array of the same shape as the time_grid input. MATLAB: `[3 4]`."""

    time_grid = np.linspace(0.0, 1.0, 12).reshape(3, 4)
    assert sawtooth(1.5, 3.0, time_grid).shape == (3, 4)


def test_amplitude_scales_the_waveform():
    time_grid = np.linspace(0.0, 1.0, 101)
    assert np.array_equal(sawtooth(3.0, 10.0, time_grid), 3.0 * sawtooth(1.0, 10.0, time_grid))


@pytest.mark.parametrize('amplitude', [np.array([1.0, 2.0]), 1.0 + 1.0j, np.inf, np.nan, 'one'])
def test_a_bad_amplitude_is_refused(amplitude):
    with pytest.raises(ValueError, match='amplitude parameter must be a finite real scalar.'):
        sawtooth(amplitude, 10.0, np.array([0.1]))


@pytest.mark.parametrize('frequency', [0.0, -1.0, np.inf, np.nan, 1.0 + 1.0j, np.array([1.0, 2.0])])
def test_a_bad_frequency_is_refused(frequency):
    with pytest.raises(ValueError, match='frequency parameter must be a positive finite real scalar.'):
        sawtooth(1.0, frequency, np.array([0.1]))


@pytest.mark.parametrize('time_grid', [np.array([0.1, np.inf]), np.array([0.1, np.nan]), np.array([0.1 + 1.0j])])
def test_a_bad_time_grid_is_refused(time_grid):
    with pytest.raises(ValueError, match='time_grid parameter must be a finite real array.'):
        sawtooth(1.0, 10.0, time_grid)
