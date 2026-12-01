"""Contract of `dcm2euler`: the wrap of alpha and gamma, the rotation it returns, and what its grumble refuses.

The wrap is the .m's `mod`, run through `mmod`, which zeroes a remainder within round-off of a whole number of turns.
So an angle one ulp inside a whole turn wraps to 0, as R2025b's `mod` returns it, where numpy's remainder leaves it
one whole turn away. Which rotation lands there depends on the sign and the last bits of the eigenvector, which LAPACK
does not promise, so the wrap is tested with the angles fixed. Every expected value below is what R2025b's
`dcm2euler` or `mod` printed.
"""

from __future__ import annotations

import importlib
import warnings

import numpy as np
import pytest

from spintropy import dcm2euler, euler2dcm

ONE_ULP_BELOW_A_TURN = float.fromhex('0x1.921fb54442d17p+2')

MODULE = importlib.import_module('spintropy.kernel.conventions.transforms.dcm2euler')


def _with_raw_angles(monkeypatch, alpha, beta, gamma):
    """dcm2euler of the rotation those angles spell, with qter2euler answering those exact bits."""

    monkeypatch.setattr(MODULE, 'qter2euler', lambda q: (alpha, beta, gamma))
    return dcm2euler(euler2dcm(alpha, beta, gamma))


# fmt: off
# The angle before the wrap, and what R2025b's mod(angle, 2*pi) returned
WRAP = [
    # One ulp inside a whole turn, from either side: exactly zero
    ( ONE_ULP_BELOW_A_TURN,  0.0),
    (-ONE_ULP_BELOW_A_TURN,  0.0),
    # A whole turn
    ( 2 * np.pi,             0.0),
    (-2 * np.pi,             0.0),
    # Two ulps inside the turn is past the band, and the remainder is kept
    ( 6.2831853071795845,    6.2831853071795845),
    (-6.2831853071795845,    1.7763568394002505e-15),
    # A tiny negative angle wraps up to the far end of the interval, not to zero
    (-1e-20,                 6.283185307179586),
    # Away from the band it is the floored remainder
    ( 0.5,                   0.5),
    (-0.5,                   5.783185307179586),
    ( 3.141592653589793,     3.141592653589793),
    (-3.141592653589793,     3.141592653589793),
]
# fmt: on


@pytest.mark.parametrize(('raw', 'expected'), WRAP)
def test_alpha_wraps_as_matlab_wraps_it(monkeypatch, raw, expected):
    assert _with_raw_angles(monkeypatch, raw, 1.0, 0.25)[0] == expected


@pytest.mark.parametrize(('raw', 'expected'), WRAP)
def test_gamma_wraps_as_matlab_wraps_it(monkeypatch, raw, expected):
    assert _with_raw_angles(monkeypatch, 0.25, 1.0, raw)[2] == expected


def test_beta_is_not_wrapped(monkeypatch):
    """Only alpha and gamma go through the wrap, as in the .m."""

    assert _with_raw_angles(monkeypatch, 0.25, ONE_ULP_BELOW_A_TURN, 0.5)[1] == ONE_ULP_BELOW_A_TURN


def test_the_answer_is_a_scalar_triple(monkeypatch):
    """Scalars in, a flat array of doubles out, whichever branch of the wrap ran."""

    angles = _with_raw_angles(monkeypatch, ONE_ULP_BELOW_A_TURN, 1.0, 0.25)

    assert angles.shape == (3,)
    assert angles.dtype == np.float64


# fmt: off
# Euler angles the rotation was built from, and what R2025b's dcm2euler returned for that matrix.
GENERAL = [
    (( 0.4,  0.5,  0.6), [0.39999999999999963, 0.4999999999999997, 0.6000000000000002]),
    ((-2.1,  2.2,  1.3), [4.183185307179587,   2.2,                1.2999999999999992]),
    (( 3.0,  0.1, -3.0), [2.9999999999999964,  0.10000000000000006, 3.28318530717959]),
    (( 0.0,  0.0,  0.0), [0.0,                 0.0,                0.0]),
]
# fmt: on


@pytest.mark.parametrize(('built_from', 'expected'), GENERAL)
def test_a_general_rotation_agrees_with_matlab(built_from, expected):
    """Agreement to round-off: numpy's eigenvector and MATLAB's are not the same in the last bits."""

    np.testing.assert_allclose(dcm2euler(euler2dcm(*built_from)), expected, rtol=0, atol=2e-14)


@pytest.mark.parametrize('built_from', [(0.4, 0.5, 0.6), (-2.1, 2.2, 1.3), (3.0, 0.1, -3.0), (0.4, np.pi, 1.1)])
def test_the_angles_rebuild_the_matrix(built_from):
    """The identity the .m's own last check tests, independent of which triple spells the rotation."""

    dcm = euler2dcm(*built_from)
    np.testing.assert_allclose(euler2dcm(*dcm2euler(dcm)), dcm, rtol=0, atol=1e-13)


def test_the_answer_unpacks_into_three_angles():
    """The Python spelling of the .m's three-output form."""

    alpha, beta, gamma = dcm2euler(euler2dcm(0.4, 0.5, 0.6))

    np.testing.assert_allclose([alpha, beta, gamma], [0.4, 0.5, 0.6], rtol=0, atol=2e-14)


@pytest.mark.parametrize(
    ('dcm', 'message'),
    [
        (np.eye(2), 'DCM must be a real 3x3 matrix'),
        (np.eye(3) * (1 + 0j), 'DCM must be a real 3x3 matrix'),
        (np.eye(3).tolist(), 'DCM must be a real 3x3 matrix'),
        (np.diag([1.0, 1.0, np.nan]), 'DCM must not contain NaN or Inf elements'),
        (np.diag([1.0, 1.0, np.inf]), 'DCM must not contain NaN or Inf elements'),
        (np.eye(3) * 1.5, 'DCM is not orthogonal to 1e-2 tolerance'),
        (np.diag([1.0, 1.0, -1.0]), 'DCM determinant is not unit to 1e-2 tolerance'),
    ],
    ids=['wrong-shape', 'complex', 'a-list', 'nan', 'inf', 'not-orthogonal', 'improper'],
)
def test_what_the_grumble_refuses(dcm, message):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match=message):
            dcm2euler(dcm)


def test_a_slightly_dirty_matrix_warns_and_still_answers():
    dcm = euler2dcm(0.4, 0.5, 0.6) * (1 + 1e-5)

    with pytest.warns(UserWarning, match='DCM is not orthogonal to 1e-6 tolerance'):
        angles = dcm2euler(dcm)

    np.testing.assert_allclose(euler2dcm(*angles), euler2dcm(0.4, 0.5, 0.6), rtol=0, atol=1e-13)


def test_a_logical_is_refused_with_the_message_of_the_m():
    with pytest.raises(ValueError, match='DCM must be a real 3x3 matrix.'):
        dcm2euler(np.eye(3, dtype=bool))


def test_an_integer_gives_what_the_same_double_gives():
    assert np.array_equal(dcm2euler(np.eye(3, dtype=int)), dcm2euler(np.eye(3)))
