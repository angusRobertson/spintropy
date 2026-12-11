"""Tests for kernel/plotting/ft_axis.py.

`ft_axis` returns the frequency axis of a Fourier transform with the right folding for odd and even point counts.
MATLAB's validation tests `mod(npoints,1)~=0`, so a whole-number double is a legal point count there, and the
validation of ft_axis admits a whole-number float for the same reason.

`ft_axis.m` builds its axis with MATLAB's `linspace`, whose rounding is not `numpy.linspace`'s, so the axis
is held here to MATLAB's bits: nineteen axes that MATLAB R2025b returned, 3954 values in all, each compared
bit for bit. `numpy.linspace` in the same formula differs from thirteen of the nineteen in at least one value.
The short axes are written out as the sixteen hexadecimal digits of each double, the long ones as the SHA-256
of those bytes.

Coverage: SCOPE31-PARTIAL - this pins the axis values to MATLAB's bits, the odd and even folding, the
whole-number float point count and the refusals.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from spintropy import ft_axis

# ft_axis(offset,sweep,npoints) in MATLAB R2025b, as num2hex prints each double of the row
MATLAB_AXES = {
    (-321.5, 12345.678, 3): 'c0b154b9db22d0e6c07418000000000840ada373b645a1ca',
    (-321.5, 12345.678, 4): 'c0b95e56c8b43958c0aa9fd6c8b43958c07418000000000040a599d6c8b43958',
    (-321.5, 12345.678, 5): 'c0b48bc56d5cfaadc0a5cd456d5cfaacc07417fffffffffc40a0c7456d5cfaae40b208c56d5cfaad',
    (-321.5, 12345.678, 6): (
        'c0b95e56c8b43958c0b154b9db22d0e5c0a29639db22d0e5c074180000000000409b2073b645a1ca40ada373b645a1ca'
    ),
    (-321.5, 12345.678, 7): (
        'c0b5ec813e5155b9c0ae11ac53171cf7c0a04a56298b8e7cc074180000000002409688ac53171cf640a90bac53171cf6'
        '40b369813e5155b9'
    ),
    (0.0, 1000.0, 5): 'c079000000000000c069000000000000000000000000000040690000000000004079000000000000',
    (10.0, 1000.0, 4): 'c07ea00000000000c06e00000000000040240000000000004070400000000000',
    (100.0, 800.0, 15): (
        'c071155555555556c06b800000000000c064d55555555554c05c555555555556c04e000000000000c01aaaaaaaaaaaa0'
        '4047555555555556405900000000000140632aaaaaaaaaab4069d55555555556407040000000000040739555555555564076'
        'eaaaaaaaaaac407a400000000000407d955555555556'
    ),
    (0.0, 1 / 3, 9): (
        'bfc2f684bda12f68bfbc71c71c71c71cbfb2f684bda12f68bfa2f684bda12f6800000000000000003fa2f684bda12f68'
        '3fb2f684bda12f683fbc71c71c71c71c3fc2f684bda12f68'
    ),
    (-0.001, 0.7, 10): (
        'bfd676c8b4395810bfd1fbe76c8b4395bfcb020c49ba5e34bfc20c49ba5e353fbfb22d0e56041893bf50624dd2f1a9fc'
        '3fb1a9fbe76c8b433fc1cac083126e973fcac083126e978c3fd1db22d0e56041'
    ),
    (0.0, 0.1, 3): 'bfa1111111111112bc500000000000003fa1111111111111',
    (0.0, 0.1, 4): 'bfa999999999999abf9999999999999a00000000000000003f9999999999999a',
}

# The SHA-256 of the same digits, as bytes, for the long axes
MATLAB_AXES_SHA256 = {
    (-321.5, 12345.678, 64): 'fb12ee1121cc1e271c583fd80655e4bd4484b9f345e7a6a183ae0c4d077549ef',
    (-321.5, 12345.678, 128): 'f0658046cca41c68bb56ed4ae336ce2246467846d4fe9a11be57c239552bbb09',
    (-321.5, 12345.678, 257): 'c74e3c5c067b3fd193614fdd4f6ff94beae144b25ed003549369f778370b974f',
    (7.5, 1000.0, 101): '5863682e0cd4929c71346851c24eff978cdff4cd6fad676f8b6fa911eb372eb7',
    (7.5, 1000.0, 256): '99eaa91e5604343f9be02b51d40bef5a11f21c04332ff009d8a96026335a6135',
    (2820.9, 6009.6, 2048): 'bacf4b92c6176ae00fe58b8db28aaf6de4731ce121d022ceb70304ec5de7fd71',
    (1000000.0, 12345.678, 1025): '2b5d2859e87af9eb7ec7627d843c59881135f0dacee344f6b9b454ba05137c66',
}


def _big_endian_bytes(axis: np.ndarray) -> bytes:
    """The doubles of an axis, most significant byte first, as num2hex prints them."""
    return np.asarray(axis, dtype='>f8').tobytes()


class TestTheAxisIsMatlabsToTheLastBit:
    """ft_axis.m's `linspace` is MATLAB's, so every value has MATLAB's bits."""

    @pytest.mark.parametrize('case', sorted(MATLAB_AXES))
    def test_a_short_axis_has_matlabs_digits(self, case):
        axis = ft_axis(*case)

        assert axis.dtype == np.float64 and axis.shape == (case[2],)
        assert _big_endian_bytes(axis).hex() == MATLAB_AXES[case]

    @pytest.mark.parametrize('case', sorted(MATLAB_AXES_SHA256))
    def test_a_long_axis_has_the_sha256_of_matlabs_digits(self, case):
        axis = ft_axis(*case)

        assert axis.dtype == np.float64 and axis.shape == (case[2],)
        assert hashlib.sha256(_big_endian_bytes(axis)).hexdigest() == MATLAB_AXES_SHA256[case]

    def test_an_integer_point_count_of_another_type_gives_the_same_bits(self):
        """ft_axis(-321.5,12345.678,int32(6)) is the double axis in MATLAB too."""
        for npoints in (np.int32(6), np.int64(6), 6.0):
            assert _big_endian_bytes(ft_axis(-321.5, 12345.678, npoints)).hex() == MATLAB_AXES[(-321.5, 12345.678, 6)]


# BUG: c21557cc17c16448789cac
@pytest.mark.xfail(strict=True, reason='a single-precision offset or sweep gives a double-precision axis')
def test_a_single_precision_sweep_gives_matlabs_single_precision_axis():
    """ft_axis(single(-321.5),single(12345.678),6) is of class single in MATLAB R2025b, with these digits."""
    axis = ft_axis(np.float32(-321.5), np.float32(12345.678), 6)

    assert axis.dtype == np.float32
    assert np.asarray(axis, dtype='>f4').tobytes().hex() == 'c5caf2b6c58aa5cfc514b1cfc3a0c00044d9039e456d1b9e'


class TestAxisValues:
    """The axis values the .m's documented behaviour gives."""

    def test_an_odd_count_is_centred_on_the_offset(self):
        np.testing.assert_allclose(ft_axis(0, 1000, 5), [-400, -200, 0, 200, 400], rtol=0, atol=1e-12)

    def test_an_even_count_drops_the_last_point_and_adds_the_offset(self):
        np.testing.assert_allclose(ft_axis(10, 1000, 4), [-490, -240, 10, 260], rtol=0, atol=1e-12)


class TestAWholeNumberFloatPointCount:
    """A whole-number float is the .m's natural point count and gives the integer's axis exactly."""

    @pytest.mark.parametrize('npoints', [3, 4, 5, 6, 101, 256])
    @pytest.mark.parametrize('as_float', [float, np.float64, np.float32])
    def test_the_axis_equals_the_integer_axis(self, npoints, as_float):
        expected = ft_axis(7.5, 1000, npoints)
        actual = ft_axis(7.5, 1000, as_float(npoints))
        np.testing.assert_array_equal(actual, expected)

    def test_the_failing_call_returns_the_documented_axis(self):
        np.testing.assert_allclose(ft_axis(0, 1000, 5.0), [-400, -200, 0, 200, 400], rtol=0, atol=1e-12)

    def test_a_numpy_integer_still_works(self):
        np.testing.assert_array_equal(ft_axis(0, 1000, np.int64(5)), ft_axis(0, 1000, 5))


class TestRefusals:
    """The validation is unchanged."""

    @pytest.mark.parametrize('npoints', [2, 2.5, 0, -4])
    def test_a_bad_point_count_is_refused(self, npoints):
        with pytest.raises(ValueError, match='npoints must be a real integer greater than 2'):
            ft_axis(0, 1000, npoints)

    def test_a_non_positive_sweep_is_refused(self):
        with pytest.raises(ValueError, match='sweep must be a positive real scalar'):
            ft_axis(0, 0, 5)
