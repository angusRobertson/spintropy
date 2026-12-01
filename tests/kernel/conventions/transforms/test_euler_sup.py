"""Contract of `euler_sup`, at the ends of its angle wrap.

The wrap runs through `mmod`, which zeroes a remainder within round-off of a whole number of turns. So an angle a few
ulps above an odd multiple of pi comes back as +pi, as R2025b's `wrapToPi` returns it, where numpy's remainder gives
about -pi. Every expected value below is what R2025b printed at 17 significant figures.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from spintropy import euler2dcm, euler_sup
from spintropy.kernel.conventions.transforms.euler_sup import _wrap_to_pi
from spintropy.matlab.mmod import mmod

# fmt: off
# x, wrapToPi(x), as R2025b printed them
WRAP_TO_PI = [
    # Inside the closed interval nothing is touched
    ( 3.1415926535897931,  3.1415926535897931),
    (-3.1415926535897931, -3.1415926535897931),
    (-3.1415926535897927, -3.1415926535897927),
    # Above +pi, within the round-off band of mod: all land on +pi
    ( 3.1415926535897936,  3.1415926535897931),
    ( 3.141592653589794,   3.1415926535897931),
    ( 3.1415926535897944,  3.1415926535897931),
    ( 3.1415926535897949,  3.1415926535897931),
    ( 3.1415926535897953,  3.1415926535897931),
    # Past the band the remainder is kept, and lands near -pi
    ( 3.1415926535897958, -3.1415926535897905),
    # About 3*pi, the same on a wider band
    ( 9.4247779607693758,  3.1415926535897896),
    ( 9.4247779607693776,  3.1415926535897931),
    ( 9.4247779607693793,  3.1415926535897931),
    ( 9.4247779607693829,  3.1415926535897931),
    ( 9.4247779607693847, -3.1415926535897878),
    # Below -pi the shifted input is a tiny negative number, whose remainder is kept and lands near +pi
    (-3.1415926535897936,  3.1415926535897931),
    (-3.141592653589794,   3.1415926535897922),
]
# fmt: on


@pytest.mark.parametrize(('angle', 'expected'), WRAP_TO_PI)
def test_the_wrap_matches_matlab_to_the_bit(angle, expected):
    assert _wrap_to_pi(np.array([angle]))[0] == expected


def test_the_wrap_runs_element_by_element():
    """Only the elements outside the closed interval move."""

    wrapped = _wrap_to_pi(np.array([0.5, 3.141592653589794, -7.0]))

    np.testing.assert_array_equal(wrapped[:2], [0.5, 3.1415926535897931])
    assert wrapped[2] == pytest.approx(-7.0 + 2 * np.pi, rel=1e-15)


def test_an_angle_in_the_band_is_the_same_input_as_pi():
    """R2025b read the same triple for both: wrapToPi makes the two inputs one input."""

    from_band = euler_sup(np.array([3.141592653589794, 1.0, 0.7]), np.array([np.pi, np.pi - 1.0, 0.7]))
    from_pi = euler_sup(np.array([np.pi, 1.0, 0.7]), np.array([np.pi, np.pi - 1.0, 0.7]))

    np.testing.assert_array_equal(from_band, from_pi)
    np.testing.assert_allclose(from_band, [2.5474305809072266, 1.3184900905688515, -1.8474305809072264], rtol=1e-12)


def test_the_band_decides_the_singular_branch():
    """Same wrapped alpha and gamma with betas adding to pi: the branch that returns exactly [-gam, pi, gam]."""

    rot_cmp = euler_sup(np.array([3.141592653589794, 1.0, np.pi]), np.array([np.pi, np.pi - 1.0, np.pi]))

    assert rot_cmp[1] == np.pi
    assert rot_cmp[0] == -rot_cmp[2]


def test_a_general_composition_is_the_matrix_product():
    """R2025b read this triple, and it spells the product of the two rotations."""

    rot_one = np.array([3.141592653589794, 0.3, 0.2])
    rot_two = np.array([0.4, 0.5, 0.6])

    rot_cmp = euler_sup(rot_one, rot_two)

    np.testing.assert_allclose(rot_cmp, [-0.19987767896969721, 0.30005532081072028, -1.7839438919675139], rtol=1e-12)
    np.testing.assert_allclose(euler2dcm(rot_cmp), euler2dcm(rot_two) @ euler2dcm(rot_one), rtol=0, atol=1e-14)


def test_the_identity_branch():
    np.testing.assert_array_equal(euler_sup(np.zeros(3), np.zeros(3)), [np.pi / 2, 0.0, -np.pi / 2])


def test_the_wrap_goes_through_the_shared_stand_in(monkeypatch):
    """One stand-in for MATLAB's mod: the wrap's divisor reaches it, and its answer is what the wrap uses."""

    module = importlib.import_module('spintropy.kernel.conventions.transforms.euler_sup')
    calls = []

    def recording_mmod(x, y):
        calls.append(y)
        return mmod(x, y)

    monkeypatch.setattr(module, 'mmod', recording_mmod)

    assert _wrap_to_pi(np.array([3.141592653589794]))[0] == 3.1415926535897931
    assert calls == [2 * np.pi]


def test_nothing_to_wrap_is_not_an_error():
    """An all-inside vector hands the stand-in an empty array, and the angles come back untouched."""

    np.testing.assert_array_equal(_wrap_to_pi(np.array([0.5, -0.5, 3.0])), [0.5, -0.5, 3.0])


# fmt: off
# x, wrapToPi(x), as R2025b printed them, around larger odd multiples of pi where the band is wider in absolute terms
WRAP_TO_PI_FAR = [
    ( 21.991148575128552,  3.1415926535897931),
    ( 21.991148575128559,  3.1415926535897931),
    ( 21.991148575128566, -3.1415926535897789),
    (-21.991148575128555, -3.1415926535897931),
    (-21.991148575128548, -3.1415926535897931),
    (-21.991148575128562,  3.1415926535897825),
    ( 34.557519189487721,  3.1415926535897931),
    ( 34.557519189487735, -3.1415926535897789),
    ( 317.30085801256905,  3.1415926535897931),
    ( 317.30085801256917,  3.1415926535897931),
    ( 317.30085801256928, -3.1415926535896297),
]
# fmt: on


@pytest.mark.parametrize(('angle', 'expected'), WRAP_TO_PI_FAR)
def test_the_round_off_band_grows_with_the_angle(angle, expected):
    """The band is relative to x/y, so a fixed absolute tolerance around the multiples of pi cannot reproduce these."""

    assert _wrap_to_pi(np.array([angle]))[0] == expected


@pytest.mark.parametrize(
    ('rot_one', 'rot_two', 'message'),
    [
        (np.zeros(2), np.zeros(3), 'rot_one must be a real finite vector with three elements.'),
        (np.zeros(3), np.array([0.0, 0.0, np.inf]), 'rot_two must be a real finite vector with three elements.'),
        ([0.0, 0.0, 0.0], np.zeros(3), 'rot_one must be a real finite vector with three elements.'),
    ],
    ids=['rot-one-too-short', 'rot-two-not-finite', 'rot-one-a-list'],
)
def test_what_the_grumble_refuses(rot_one, rot_two, message):
    with pytest.raises(ValueError, match=message):
        euler_sup(rot_one, rot_two)
